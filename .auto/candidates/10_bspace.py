"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (baseline 2 = the E2D pipeline of the research log): task arithmetic,
    W = W_base + lam * sum_i tau_i,  lam = 0.5."""
import json, os, re
import torch

METHOD = "b_space_calibrated_ta"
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


def merge(W, taus, key, factors=None):
    """Output-space calibration before merging (in the spirit of Pico, arXiv 2604.16826): LoRA branches reuse a few
    shared directions of B, which a plain sum over-weights. With U = left singular vectors of [s_1 B_1 ... s_k B_k],
    n_d = sum_i e_id / max_i e_id is the soft number of branches using direction d (e_id = branch i's energy share
    on d); each B_i is replaced by U diag(1/n_d) U^T B_i, the calibrated updates are summed, and the sum is rescaled to
    the Frobenius norm of the task-arithmetic update LAM * sum(tau_i)."""
    ta = LAM * sum(taus)
    if factors is None or len(factors) < 2: return W + ta
    Bc = torch.cat([s * B for A, B, s in factors], dim=1)
    U, S, _ = torch.linalg.svd(Bc, full_matrices=False); U = U[:, S > S[0] * 1e-6]
    P = [(U.t() @ (s * B)).pow(2).sum(1) for A, B, s in factors]          # energy of each branch on each direction
    E = torch.stack([p / p.sum().clamp(min=1e-12) for p in P])            # k x d
    n = (E / E.max(0).values.clamp(min=1e-12)).sum(0)
    upd = sum((U @ ((U.t() @ (s * B)) / n[:, None])) @ A for A, B, s in factors)
    return W + upd * (ta.norm() / upd.norm().clamp(min=1e-12))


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
        sd[k].data.copy_(merge(W, [tau(b, k) for b in branches if k in b], k, [b[k] for b in branches if k in b]).to(sd[k].dtype))
    return m.eval()
