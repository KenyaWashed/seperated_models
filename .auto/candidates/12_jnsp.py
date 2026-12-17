"""E2D-1.2B candidate 12: Joint Null-Space Projection (JNSP / NSC, arXiv:2603.26317).

Projects each LoRA task vector tau_i onto the orthogonal complement of the union
of other branches' dominant right-singular subspaces before combining, eliminating
cross-task subspace collisions without requiring validation data.
"""
import json
import os
import re
import torch

METHOD = "jnsp"
LAM = 0.6
ENERGY = 0.5
ALPHA = 0.0


def load_branch(adapter_dir):
    """peft adapter dir -> {base weight key: (A [r,in], B [out,r], scale)}."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    out = {}
    for k, v in sd.items():
        if ".lora_A." not in k:
            continue
        mod = re.sub(r"^base_model\.model\.", "", k.split(".lora_A.")[0])
        out[mod + ".weight"] = (v.float(), sd[k.replace(".lora_A.", ".lora_B.")].float(), scale)
    return out


def tau(branch, key):
    A, B, s = branch[key]
    return s * (B @ A)


def _dom_right_basis(A, B, s):
    """Fast orthonormal basis for the top ENERGY fraction of singular energy of s*B@A."""
    Q, R = torch.linalg.qr(A.T, mode="reduced")  # in x r
    M = (s * B) @ R.T                            # out x r
    _, S, Vh = torch.linalg.svd(M, full_matrices=False)
    e = S.pow(2)
    tot = e.sum()
    if tot <= 0:
        return Q[:, :0]
    cum = torch.cumsum(e, dim=0) / tot
    q = int((cum < ENERGY).sum().item()) + 1
    q = max(1, min(q, max(1, len(S) // 2)))
    return Q @ Vh[:q].T                          # in x q


def merge_ab(W, abs_list):
    if len(abs_list) == 1 or W.dim() != 2:
        return W + 0.5 * sum(s * (B @ A) for A, B, s in abs_list)
    bases = [_dom_right_basis(A, B, s) for A, B, s in abs_list]
    acc = torch.zeros_like(W)
    for i, (A, B, s) in enumerate(abs_list):
        t = s * (B @ A)
        others = [bases[j] for j in range(len(abs_list)) if j != i and bases[j].shape[1] > 0]
        if others:
            Q_other, _ = torch.linalg.qr(torch.cat(others, dim=1), mode="reduced")
            proj = (t @ Q_other) @ Q_other.T
            t = t - (1.0 - ALPHA) * proj
        acc += t
    return W + LAM * acc


def merge(W, taus, key):
    if len(taus) == 1 or W.dim() != 2:
        return W + 0.5 * sum(taus)
    bases = []
    for t in taus:
        _, S, Vh = torch.linalg.svd(t, full_matrices=False)
        e = S.pow(2)
        tot = e.sum()
        if tot <= 0:
            bases.append(Vh[:0].T)
            continue
        cum = torch.cumsum(e, dim=0) / tot
        q = max(1, min(int((cum < ENERGY).sum().item()) + 1, max(1, len(S) // 2)))
        bases.append(Vh[:q].T)
    acc = torch.zeros_like(W)
    for i, t in enumerate(taus):
        others = [bases[j] for j in range(len(taus)) if j != i and bases[j].shape[1] > 0]
        if others:
            Q_other, _ = torch.linalg.qr(torch.cat(others, dim=1), mode="reduced")
            t = t - (1.0 - ALPHA) * ((t @ Q_other) @ Q_other.T)
        acc += t
    return W + LAM * acc


@torch.no_grad()
def build(base_id, adapter_dirs, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
    branches = [load_branch(d) for d in adapter_dirs]
    keys = sorted(set().union(*[b.keys() for b in branches]))
    sd = dict(m.named_parameters())
    for k in keys:
        if k not in sd:
            raise KeyError(f"adapter key {k} not in the base model")
        W = sd[k].data.float()
        abs_list = [b[k] for b in branches if k in b]
        sd[k].data.copy_(merge_ab(W, abs_list).to(sd[k].dtype))
    return m.eval()
