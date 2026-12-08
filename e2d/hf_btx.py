"""BTX composition of pretrained HF models that share one ancestor (e.g. Qwen2.5-0.5B, -Instruct, -Coder):
every non-MLP weight (embeddings, attention, norms, head) is AVERAGED, every MLP is kept and becomes one expert of a
per-layer mixture. The router starts at zero (uniform weights); with top_k == N and a zero router the MoE layer is the
mean of the members' MLP outputs, i.e. a "soup" that keeps all FFNs. Training the router (+ everything) is the BTX
fine-tune."""
import copy, torch, torch.nn as nn, torch.nn.functional as F


class MoEMLP(nn.Module):
    def __init__(self, mlps, d, top_k=2):
        super().__init__(); self.experts = nn.ModuleList(mlps); self.top_k = top_k
        self.router = nn.Linear(d, len(mlps), bias=False); nn.init.zeros_(self.router.weight)

    def forward(self, x):
        w = F.softmax(self.router(x).float(), -1)
        if self.top_k < len(self.experts):
            v, i = w.topk(self.top_k, -1); w = torch.zeros_like(w).scatter(-1, i, v / v.sum(-1, keepdim=True))
        w = w.to(x.dtype)  # dense evaluation of all experts (CPU probes; fine for N <= 4)
        return sum(w[..., j:j + 1] * e(x) for j, e in enumerate(self.experts))


def build_btx(names, top_k=None, dtype=torch.float32, soup_mlp=False, ta_base=None, lam=None):
    """ta_base + lam: TASK ARITHMETIC, one dense model theta = base + sum_i lam_i (theta_i - base) (lam scalar or list;
    lam = 1/N is the plain soup). Otherwise BTX (or the soup with soup_mlp=True)."""
    from transformers import AutoModelForCausalLM
    ms = [AutoModelForCausalLM.from_pretrained(n, dtype=dtype) for n in names]
    if ta_base is not None:
        b = AutoModelForCausalLM.from_pretrained(ta_base, dtype=dtype); sb = b.state_dict(); sds = [m.state_dict() for m in ms]
        ls = lam if isinstance(lam, (list, tuple)) else [lam] * len(ms)
        b.load_state_dict({k: (sb[k].float() + sum(l_ * (sd[k].float() - sb[k].float()) for l_, sd in zip(ls, sds))).to(dtype) for k in sb})
        return b
    mlps0 = [copy.deepcopy(l.mlp) for l in ms[0].model.layers]  # member 0's own MLPs, before averaging overwrites them
    base = ms[0]; sds = [m.state_dict() for m in ms]
    avg = {k: sum(sd[k].float() for sd in sds).div(len(sds)).to(dtype) for k in sds[0]}
    base.load_state_dict(avg)  # MLP weights also averaged here; replaced below unless soup_mlp
    if not soup_mlp:
        d = base.config.hidden_size
        for li, layer in enumerate(base.model.layers):
            layer.mlp = MoEMLP([mlps0[li]] + [m.model.layers[li].mlp for m in ms[1:]], d, top_k or len(ms))
    return base
