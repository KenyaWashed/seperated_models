"""E2D-1.2B candidate 13: OrthoMerge / Orthogonal-Residual Decoupling (Yang et al., arXiv:2602.05943).

Decouples each task vector row-wise into tangent (orthogonal to W) and radial
(parallel to W) components, merges the tangent components cleanly while damping
radial drift, and softly preserves base row norms (hyperspherical geometry).
"""
import json
import os
import re
import torch

METHOD = "orthomerge_decoupled"
LAM = 0.6
RADIAL_DAMP = 0.25
NORM_BLEND = 0.5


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


def merge(W, taus, key):
    if len(taus) == 1 or W.dim() != 2:
        return W + 0.5 * sum(taus)
    w_norm2 = W.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-8)
    t_sum = torch.zeros_like(W)
    r_sum = torch.zeros_like(W)
    for t in taus:
        r = ((t * W).sum(dim=-1, keepdim=True) / w_norm2) * W
        t_sum += (t - r)
        r_sum += r
    W_new = W + LAM * (t_sum + RADIAL_DAMP * r_sum)
    if NORM_BLEND > 0:
        w_n = W.norm(dim=-1, keepdim=True)
        new_n = W_new.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        scale = (1.0 - NORM_BLEND) + NORM_BLEND * (w_n / new_n)
        W_new = W_new * scale
    return W_new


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
        sd[k].data.copy_(merge(W, [tau(b, k) for b in branches if k in b], k).to(sd[k].dtype))
    return m.eval()
