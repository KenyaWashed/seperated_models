"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (baseline 2 = the E2D pipeline of the research log): task arithmetic,
    W = W_base + lam * sum_i tau_i,  lam = 0.5."""
import json, os, re
import torch

METHOD = "ta_then_ensemble_distill"
LAM = 0.5
DISTILL_STEPS, DISTILL_BS, DISTILL_LR, DISTILL_CTX = 40, 2, 1e-4, 256


def load_branch(adapter_dir):
    """peft adapter dir -> {base weight key: (A [r,in], B [out,r], scale)}."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    out = {}
    for k, v in sd.items():
        if ".lora_A." not in k: continue
        mod = re.sub(r"^base_model\.model\.", "", k.split(".lora_A.")[0])
        out[mod + ".weight"] = (v.float(), sd[k.replace(".lora_A.", ".lora_B.")].float(), scale)
    return out


def tau(branch, key):
    A, B, s = branch[key]
    return s * (B @ A)


def merge(W, taus, key):
    """W: base weight (float32), taus: list of task vectors for this key (one per branch that adapted it)."""
    return W + LAM * sum(taus)


@torch.no_grad()
def build(base_id, adapter_dirs, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
    branches = [load_branch(d) for d in adapter_dirs]
    keys = sorted(set().union(*[b.keys() for b in branches]))
    sd = dict(m.named_parameters())
    for k in keys:
        if k not in sd: raise KeyError(f"adapter key {k} not in the base model")
        W = sd[k].data.float()
        sd[k].data.copy_(merge(W, [tau(b, k) for b in branches if k in b], k).to(sd[k].dtype))
    m = distill(m, base_id, branches)
    return m.eval()


def _contexts(seed=0):
    """Unlabelled inputs from the branches' TRAIN splits (no labels, no evaluation items)."""
    import random
    from datasets import load_dataset
    xs = [f"{e['passage']}\nQuestion: {e['question']}?\nAnswer:" for e in load_dataset("google/boolq", split="train").select(range(400))]
    xs += [f"Question: {e['question']}\nAnswer:" for e in load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(400))]
    xs += [e["sentence"].replace("_", e["option1"]) for e in load_dataset("allenai/winogrande", "winogrande_xl", split="train").select(range(400))]
    random.Random(seed).shuffle(xs); return xs


def distill(m, base_id, branches):
    """Ensemble-to-dense distillation (FuseLLM, arXiv 2401.10491): teachers are the branches (base + tau_i);
    the merged model gets a LoRA (rank 16) trained to match the AVERAGE of the teachers' next-token distributions
    (KL(p_ens || p_student)) on unlabelled inputs, then the LoRA is merged back: same parameter count."""
    import copy
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(base_id); xs = _contexts()
    teachers = []
    with torch.no_grad():
        for b in branches:
            t = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16); sd = dict(t.named_parameters())
            for k in b: sd[k].data.add_(tau(b, k).to(sd[k].dtype))
            teachers.append(t.eval())
    torch.set_grad_enabled(True)  # build() runs under no_grad
    m.train(); pm = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", exclude_modules=["lm_head"]))
    opt = torch.optim.AdamW([q for q in pm.parameters() if q.requires_grad], lr=DISTILL_LR)
    for step in range(DISTILL_STEPS):
        batch = xs[step * DISTILL_BS:(step + 1) * DISTILL_BS]; loss_v = 0.0
        for x in batch:
            ids = torch.tensor([tok(x)["input_ids"][-DISTILL_CTX:]])
            with torch.no_grad():
                p_ens = sum(F.softmax(t(input_ids=ids).logits.float(), -1) for t in teachers) / len(teachers)
            logq = F.log_softmax(pm(input_ids=ids).logits.float(), -1)
            loss = (p_ens * (p_ens.clamp_min(1e-12).log() - logq)).sum(-1).mean() / len(batch)
            loss.backward(); loss_v += loss.item()
        opt.step(); opt.zero_grad(set_to_none=True)
        if (step + 1) % 10 == 0: print("distill step", step + 1, "kl", round(loss_v, 4), flush=True)
    del teachers
    torch.set_grad_enabled(False)
    return pm.merge_and_unload()
