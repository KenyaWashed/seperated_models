"""E2D-1.2B candidate 11: WUDI-Merging (Cheng et al., arXiv:2503.08099).

Solves the data-free subspace interference minimization objective per linear layer:
    min_D sum_i ||(D - tau_i) tau_i^T||_F^2
Using the LoRA right-factor subspace span(A_1^T, ..., A_K^T), the exact normal equation
    D (sum_i tau_i^T tau_i + eps I) = sum_i tau_i (tau_i^T tau_i)
reduces to an (m x m) linear system with m <= K*r, running in milliseconds on CPU.
"""
import json
import os
import re
import torch

METHOD = "wudi_merging"
LAM = 1.0
REG = 1e-6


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


def merge_ab(W, abs_list):
    """Fast exact WUDI solve in the right-factor subspace of LoRA adapters."""
    if len(abs_list) == 1 or W.dim() != 2:
        return W + 0.5 * sum(s * (B @ A) for A, B, s in abs_list)
    A_cat = torch.cat([A for A, _, _ in abs_list], dim=0)  # (K*r) x in
    Q, _ = torch.linalg.qr(A_cat.T, mode="reduced")         # in x m
    m = Q.shape[1]
    if m == 0:
        return W
    sum_S = torch.zeros((m, m), dtype=torch.float32)
    rhs = torch.zeros((W.shape[0], m), dtype=torch.float32)
    for A, B, s in abs_list:
        C = (s * B) @ (A @ Q)  # out x m
        S_i = C.T @ C          # m x m
        sum_S += S_i
        rhs += C @ S_i
    eps = REG * (torch.trace(sum_S) / max(1, len(abs_list))).clamp_min(1e-8)
    sys_mat = sum_S + eps * torch.eye(m, dtype=torch.float32)
    D_sub = torch.linalg.solve(sys_mat.T, rhs.T).T
    return W + LAM * (D_sub @ Q.T)


def merge(W, taus, key):
    """Fallback merge from dense task vectors (same WUDI normal equation)."""
    if len(taus) == 1 or W.dim() != 2:
        return W + 0.5 * sum(taus)
    M = torch.cat(taus, dim=0)  # (K*out) x in
    _, S_m, Vh_m = torch.linalg.svd(M, full_matrices=False)
    keep = S_m > (S_m[0] * 1e-5)
    Q = Vh_m[keep].T
    m = Q.shape[1]
    if m == 0:
        return W
    sum_S = torch.zeros((m, m), dtype=torch.float32)
    rhs = torch.zeros((W.shape[0], m), dtype=torch.float32)
    for t in taus:
        C = t @ Q
        S_i = C.T @ C
        sum_S += S_i
        rhs += C @ S_i
    eps = REG * (torch.trace(sum_S) / max(1, len(taus))).clamp_min(1e-8)
    sys_mat = sum_S + eps * torch.eye(m, dtype=torch.float32)
    D_sub = torch.linalg.solve(sys_mat.T, rhs.T).T
    return W + LAM * (D_sub @ Q.T)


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
