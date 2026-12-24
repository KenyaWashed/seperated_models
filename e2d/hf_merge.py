"""E2D for PRETRAINED HuggingFace LLaMA/Qwen2-style models: width-merge K same-architecture checkpoints (same tokenizer,
same config shapes; e.g. Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct) into ONE model of width K*D whose logits equal the
mean of the members' logits at init (exact), then wire the members with trainable low-rank connectors.

Layout: every hidden vector is the concatenation [h_1 | ... | h_K]. Embeddings, q/k/v/o, gate/up/down are block-diagonal
(attention heads and KV heads are concatenated in member order, so grouped-query attention keeps each member's query
heads on its own KV heads). Every RMSNorm becomes a per-member GroupRMSNorm. The LM head is [U_1 ... U_K] / K.

Connectors: each merged linear y = W x gets  y_i += sum_{j: M[i][j]} B_ij (A_j x_j)  with B = 0 at init, so the merged
model is still exactly the logit ensemble. M = off-diagonal pattern ("cross": members read each other), the diagonal
("diag": the same budget spent on per-member LoRA, the control), or both ("full").
"""
import torch
import torch.nn as nn


class HFGroupRMSNorm(nn.Module):
    def __init__(self, K, d, eps, weight):
        super().__init__(); self.K, self.d, self.eps = K, d, eps; self.weight = nn.Parameter(weight.clone())

    def forward(self, x):
        s = x.shape; dt = x.dtype; v = x.float().view(*s[:-1], self.K, self.d)
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * v.view(s).to(dt)


class HeadNorm(nn.Module):
    """Qwen3-style per-head q/k RMSNorm for a merge: input (..., K*n_heads, head_dim); member k's heads use weight[k]."""
    def __init__(self, K, eps, weight):
        super().__init__(); self.K, self.eps = K, eps; self.weight = nn.Parameter(weight.clone())  # K x head_dim

    def forward(self, x):
        s = x.shape; dt = x.dtype; v = x.float().view(*s[:-2], self.K, s[-2] // self.K, s[-1])
        v = v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight[:, None, :] * v).view(s).to(dt)


class CrossLinear(nn.Module):
    """A frozen block-diagonal linear plus low-rank connectors between member groups."""
    off = False  # global switch (class attribute): True = connectors off = exactly the ensemble
    def __init__(self, base, K, r, M):
        super().__init__(); self.K, self.r = K, r
        self.din, self.dout = base.in_features // K, base.out_features // K
        W = base.weight.data  # keep only the K diagonal blocks: K x less memory and compute than the dense zeros
        self.register_buffer("Wb", torch.stack([W[i * self.dout:(i + 1) * self.dout, i * self.din:(i + 1) * self.din] for i in range(K)]).clone())
        self.register_buffer("bias", None if base.bias is None else base.bias.data.clone())
        self.register_buffer("M", torch.ones(K, K) - torch.eye(K) if M == "bus" else torch.tensor(M, dtype=torch.float32))
        self.A = nn.Parameter(torch.randn(K, r, self.din, device=W.device) / self.din ** 0.5)
        self.bus = M == "bus"  # bus: one shared rank-r channel, B per READER (cost linear in K)
        self.B = nn.Parameter(torch.zeros(*((K,) if self.bus else (K, K)), self.dout, r, device=W.device))

    def forward(self, x):
        s = x.shape[:-1]; xg = x.view(*s, self.K, self.din)
        y = torch.einsum("...kd,kod->...ko", xg, self.Wb.to(x.dtype))
        z = torch.einsum("...kd,krd->...kr", xg.to(self.A.dtype), self.A)
        if CrossLinear.off: pass  # connectors switched off: the merged model is exactly the ensemble (self-distillation teacher)
        elif self.bus: y = y + torch.einsum("...ir,ior->...io", z.sum(-2, keepdim=True) - z, self.B).to(y.dtype)
        else: y = y + torch.einsum("...jr,ijor,ij->...io", z, self.B, self.M).to(y.dtype)
        y = y.reshape(*s, self.K * self.dout)
        return y if self.bias is None else y + self.bias.to(y.dtype)


def _bd(ws):  # block-diagonal of a list of 2D weights
    return torch.block_diag(*ws)


@torch.no_grad()
def merge_hf(models, dtype=torch.float32, tie=False):
    """Exact width merge of K HF causal LMs (LLaMA/Qwen2 family). Returns a new HF model of the same class.
    tie=True (members with tied embeddings only): the merged LM head shares the concatenated embedding and the 1/K of
    the mean is folded into the final per-member RMSNorm, which keeps the merge exact and saves a K*V*D head matrix."""
    K = len(models); c0 = models[0].config; cfg = c0.__class__.from_dict(c0.to_dict())
    D, H, KV = c0.hidden_size, c0.num_attention_heads, c0.num_key_value_heads
    hd = getattr(c0, "head_dim", None) or D // H
    cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads = K * D, K * H, K * KV
    cfg.intermediate_size = K * c0.intermediate_size; cfg.head_dim = hd
    if tie: assert all(getattr(m.config, "tie_word_embeddings", False) for m in models), "tie needs tied members"
    cfg.tie_word_embeddings = bool(tie)
    prev = torch.get_default_dtype(); torch.set_default_dtype(dtype)  # build directly in the target dtype (fp16 halves CPU RAM)
    try: big = models[0].__class__(cfg)
    finally: torch.set_default_dtype(prev)
    sd = [m.state_dict() for m in models]; heads = {}
    big_sd = big.state_dict(); assert set(big_sd) == set(big_sd), "keys"
    for k, v in big_sd.items():  # write each merged tensor straight into the new model (no second full copy in RAM)
        if tie and k == "lm_head.weight": continue   # shares the embedding
        src = [s[k] if k in s else (s["model.embed_tokens.weight"] if k == "lm_head.weight" else None) for s in sd]
        if any(t is None for t in src): raise KeyError(k)
        if k == "model.embed_tokens.weight": t = torch.cat(src, 1)
        elif k == "lm_head.weight": t = torch.cat(src, 1) / K
        elif k.endswith("q_norm.weight") or k.endswith("k_norm.weight"): heads[k[:-7]] = torch.stack(src); continue
        elif k == "model.norm.weight" and tie: t = torch.cat(src, 0) / K   # the mean's 1/K, folded into the final norm
        elif k.endswith("norm.weight"): t = torch.cat(src, 0)
        elif v.dim() == 2: t = _bd(src)
        elif v.dim() == 1: t = torch.cat(src, 0)  # q/k/v biases
        else: raise ValueError(k)
        assert t.shape == v.shape, (k, t.shape, v.shape); v.copy_(t.to(v.dtype)); del t
    eps = getattr(c0, "rms_norm_eps", 1e-6)
    for name, mod in list(big.named_modules()):
        for cn, ch in list(mod.named_children()):
            full = f"{name}.{cn}" if name else cn
            if full in heads: setattr(mod, cn, HeadNorm(K, eps, heads[full].to(dtype)))
            elif "RMSNorm" in ch.__class__.__name__:
                setattr(mod, cn, HFGroupRMSNorm(K, D, eps, ch.weight.data))
    big.e2d_K = K
    return big


LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def pattern(kind, K):
    if kind == "bus": return "bus"
    if kind == "star":  # member 0 (the base model) is the hub: it reads every member and every member reads it
        return [[1 if i != j and (i == 0 or j == 0) else 0 for j in range(K)] for i in range(K)]
    return [[1 if (i != j if kind == "cross" else i == j if kind == "diag" else True) else 0 for j in range(K)] for i in range(K)]


@torch.no_grad()
def set_member_weights(big, w):
    """Weighted logit ensemble z = sum_k w_k z_k (sum w = 1) instead of the plain mean, still exact: scale member k's
    slice of the tied final norm (or of the untied head) by K * w_k."""
    K = big.e2d_K; D = big.config.hidden_size // K
    t = big.model.norm.weight if big.config.tie_word_embeddings else big.lm_head.weight
    for k in range(K):
        if t.dim() == 1: t[k * D:(k + 1) * D] *= K * w[k]
        else: t[:, k * D:(k + 1) * D] *= K * w[k]
    big.e2d_w = list(w)


def add_connectors(big, r=16, kind="cross", where=LINEARS, layers=None):
    """Freeze the merged model and add trainable connectors (returns the list of trainable parameters).
    layers: optional list of decoder-layer indices that get connectors (default: every layer)."""
    K = big.e2d_K; M = pattern(kind, K)
    keep = None if layers is None else {f"layers.{i}." for i in layers}
    for q in big.parameters(): q.requires_grad_(False)
    for name, mod in list(big.named_modules()):
        on = keep is None or any(k in name + "." for k in keep)  # layers without connectors still keep only the K
        for cn, ch in list(mod.named_children()):                # diagonal blocks (r=0), never the dense zeros
            if cn in where and isinstance(ch, nn.Linear) and (on or ".layers." in "." + name + "."):
                setattr(mod, cn, CrossLinear(ch, K, r if on else 0, M).to(ch.weight.device))
    return [q for q in big.parameters() if q.requires_grad and q.numel()]


def load_merged(ck, dtype=torch.float32, device="cpu"):
    """Rebuild a healed merge from heal_hf.py's checkpoint dict (members are re-downloaded, connectors loaded)."""
    from transformers import AutoModelForCausalLM
    big = merge_hf([AutoModelForCausalLM.from_pretrained(n, dtype=dtype) for n in ck["members"]], dtype=dtype, tie=ck.get("tie", False)).to(device)
    if ck.get("weights"): set_member_weights(big, ck["weights"])
    add_connectors(big, r=ck["r"], kind=ck["kind"], layers=ck.get("layers")); big.load_state_dict(ck["state"], strict=False)
    return big
