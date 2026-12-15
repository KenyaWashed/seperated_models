"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (baseline 2 = the E2D pipeline of the research log): task arithmetic,
    W = W_base + lam * sum_i tau_i,  lam = 0.5."""
import json, os, re
import torch

METHOD = "pcb"
LAM = 1.0
KEEP = 0.2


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
    """PCB-merging (arXiv 2410.02396), per matrix: intra-balance b_intra_i = softmax over entries of
    n * norm(tau_i^2); inter-balance b_inter_i = sum_j softmax(norm(tau_i * tau_j)); b_i = b_intra_i * b_inter_i;
    drop all but the top KEEP fraction of each b_i, then tau = sum(b_i tau_i) / sum(b_i); W + LAM * tau.
    norm(x) = x / mean|x|. Softmaxes are over the matrix entries (numerically: exp(x - max))."""
    n = len(taus); sm = lambda x: torch.softmax(x.flatten(), 0).view_as(x)
    nm = lambda x: x / x.abs().mean().clamp(min=1e-12)
    bs = []
    for i, t in enumerate(taus):
        b = sm(n * nm(t * t)) * sum(sm(nm(t * u)) for u in taus)
        thr = b.flatten().kthvalue(max(1, int((1 - KEEP) * b.numel()))).values
        bs.append(b * (b >= thr))
    den = sum(bs).clamp(min=1e-30)
    return W + LAM * sum(b * t for b, t in zip(bs, taus)) / den * (sum(bs) > 0)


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
