"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (baseline 2 = the E2D pipeline of the research log): task arithmetic,
    W = W_base + lam * sum_i tau_i,  lam = 0.5."""
import json, os, re
import torch

METHOD = "orthogonality_adjusted_ta"
LAM = 0.5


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
    """Orthogonality-adjusted task arithmetic (E2D-1.2B): per matrix, branch i gets
    lam_i = 1 / (1 + sum_{j != i} max(0, cos(tau_i, tau_j))). Orthogonal branches keep their full update (no 1/2 or 1/K
    dilution); overlapping directions are shared. Motivation: Model Stock showed near-zero cosines between branches.
    Related: inter-LoRA orthogonality (arXiv 2510.03262), decouple-and-orthogonalize merging (arXiv 2505.15875)."""
    k = len(taus)
    if k == 1: return W + taus[0]
    f = [t.flatten() for t in taus]
    cos = [[0.0 if i == j else float(torch.nn.functional.cosine_similarity(f[i], f[j], dim=0).clamp(min=0)) for j in range(k)] for i in range(k)]
    return W + sum(t / (1 + sum(cos[i])) for i, t in enumerate(taus))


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
