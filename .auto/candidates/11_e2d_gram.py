"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (baseline 2 = the E2D pipeline of the research log): task arithmetic,
    W = W_base + lam * sum_i tau_i,  lam = 0.5."""
import json, os, re
import torch

METHOD = "e2d_gram"
LAM = 0.5
ALPHA = 0.9          # RegMean off-diagonal shrinkage (paper default)
N_PER, CTX, FULL_MAX = 64, 256, 2048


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
    G = grams(m, base_id, [k[:-len(".weight")] for k in keys])
    K = len(branches)
    for k in keys:
        if k not in sd: raise KeyError(f"adapter key {k} not in the base model")
        W = sd[k].data.float(); taus = [tau(b, k) for b in branches if k in b]
        if len(taus) < K or k[:-7] not in G[0]: sd[k].data.copy_((W + LAM * sum(taus)).to(sd[k].dtype)); continue
        sd[k].data.copy_(gram_merge(W, taus, [g[k[:-7]] for g in G], K).to(sd[k].dtype))
    return m.eval()


def _task_inputs():
    """Unlabelled inputs per branch task, from TRAIN splits (no labels, no evaluation items)."""
    from datasets import load_dataset
    r = [f"{e['passage']}\nQuestion: {e['question']}?\nAnswer:" for e in load_dataset("google/boolq", split="train").select(range(N_PER))]
    k = [f"Question: {e['question']}\nAnswer:" for e in load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(N_PER))]
    c = [e["sentence"].replace("_", e["option1"]) for e in load_dataset("allenai/winogrande", "winogrande_xl", split="train").select(range(N_PER))]
    return [r, k, c]   # same order as the branches: reading, knowledge, common


@torch.no_grad()
def grams(m, base_id, mods):
    """Per task i, per Linear: G_i = X_i^T X_i of the layer INPUTS on the base model (full matrix for in_dim <=
    FULL_MAX, diagonal otherwise), normalised by the token count."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_id); out = []
    for xs in _task_inputs():
        acc, n = {}, [0]
        def hook(name):
            def f(mod, inp, outp):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                g = x.t() @ x if x.shape[1] <= FULL_MAX else x.pow(2).sum(0)
                acc[name] = acc.get(name, 0) + g
            return f
        hs = [m.get_submodule(nm).register_forward_hook(hook(nm)) for nm in mods]
        tokens = 0
        for x in xs:
            ids = torch.tensor([tok(x)["input_ids"][-CTX:]]); tokens += ids.shape[1]; m(input_ids=ids)
        for h in hs: h.remove()
        out.append({k: v / tokens for k, v in acc.items()})
    return out


def gram_merge(W, taus, Gs, K):
    """E2D-Gram (RegMean, arXiv 2212.09849 / RegMean++ 2508.03121, anchored to task arithmetic):
    W* = W + [(sum_i G~_i)^-1 sum_i G~_i (K LAM tau_i)^T]^T with G~ = ALPHA G + (1-ALPHA) diag(G).
    Equal Grams give exactly task arithmetic W + LAM sum tau_i; unequal Grams weight each branch along the input
    directions its own task uses."""
    if Gs[0].dim() == 1:   # diagonal Gram: per input channel weights
        tot = sum(Gs).clamp(min=1e-8)
        return W + K * LAM * sum(t * (g / tot)[None, :] for t, g in zip(taus, Gs))
    Gt = [ALPHA * g + (1 - ALPHA) * torch.diag(torch.diag(g)) for g in Gs]
    S = sum(Gt); S = S + 1e-6 * torch.eye(S.shape[0]) * torch.diag(S).mean()
    rhs = sum(g @ (K * LAM * t).t() for g, t in zip(Gt, taus))
    return W + torch.linalg.solve(S, rhs).t()
