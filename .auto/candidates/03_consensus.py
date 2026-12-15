"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (baseline 2 = the E2D pipeline of the research log): task arithmetic,
    W = W_base + lam * sum_i tau_i,  lam = 0.5."""
import json, os, re
import torch

METHOD = "consensus_tall"
LAM = 0.5
LT = 0.4
MIN_AGREE = 2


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
    """Consensus merging with TALL masks (arXiv 2405.07813): branch i 'cares' about an entry if
    |tau_i| >= LT * |tau_sum - tau_i|; keep the summed vector only where at least MIN_AGREE branches care."""
    s = sum(taus)
    if len(taus) < MIN_AGREE: return W + LAM * s
    votes = sum((t.abs() >= LT * (s - t).abs()).float() for t in taus)
    return W + LAM * s * (votes >= MIN_AGREE)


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
    return m.eval()
