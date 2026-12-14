"""Routed task vectors: sparse activation at the SEQUENCE level (Twin-Merging / EMR-Merging / LoRA-MoE family).

Why: every static merge we tried (task arithmetic, keep_mlp, TIES, TSV, Fisher, sparse MLP vectors) trades BoolQ
against MMLU: averaging makes the experts interfere. Here nothing is averaged. One shared model (the base, or a
task-arithmetic merge) stays intact, and each expert's task vector tau_e = theta_e - theta_shared is stored as a
truncated SVD (B_e @ A_e, rank r) on every 2-D Linear inside the decoder layers. A tiny router (logistic regression
on the shared model's mean hidden state at one layer) picks ONE expert per sequence, or none. Only that expert's
low-rank delta is active, so the active parameter count stays ~ shared + one delta, the total stays under budget
(Qwen3-0.6B + 3 experts at r=128: ~0.84B), and each task sees its own expert unaveraged.

    shared(x) + B_e A_e x      for every Linear W in the layers, e = router(x) (-1 = no delta)

rank 0 = exact (uncompressed) deltas, for an upper bound (total parameters then grow K-fold; report them)."""
import re, torch, torch.nn as nn, torch.nn.functional as F


class RoutedLinear(nn.Module):
    def __init__(self, base, factors):
        """factors: list over experts of (A [r, in], B [out, r]) or (None, tau [out, in]) for exact deltas."""
        super().__init__(); self.base = base; self.sel = None
        self.A = nn.ParameterList([nn.Parameter(a, requires_grad=False) if a is not None else nn.Parameter(torch.empty(0), requires_grad=False) for a, _ in factors])
        self.B = nn.ParameterList([nn.Parameter(b, requires_grad=False) for _, b in factors])

    def forward(self, x):
        y = self.base(x)
        if self.sel is None: return y
        out = y.clone()
        for e in range(len(self.B)):
            rows = (self.sel == e).nonzero(as_tuple=True)[0]
            if rows.numel() == 0: continue
            xe = x.index_select(0, rows); A, B = self.A[e], self.B[e]
            d = xe @ B.t().to(xe.dtype) if A.numel() == 0 else (xe @ A.t().to(xe.dtype)) @ B.t().to(xe.dtype)
            out.index_add_(0, rows, d.to(out.dtype))
        return out


def _targets(model):
    """(name, module) of every 2-D Linear inside the decoder layers (attention / linear attention / MLP projections)."""
    return [(n, mod) for n, mod in model.named_modules() if isinstance(mod, nn.Linear) and ".layers." in n]


@torch.no_grad()
def compress(shared_sd, expert_sd, names, rank):
    """-> {module name: (A, B)} and the fraction of ||tau||_F^2 kept."""
    out, kept, tot = {}, 0.0, 0.0
    for n in names:
        k = n + ".weight"; tau = expert_sd[k].float() - shared_sd[k].float(); tot += tau.pow(2).sum().item()
        if rank <= 0 or rank >= min(tau.shape): out[n] = (None, tau.half()); kept += tau.pow(2).sum().item(); continue
        U, S, Vh = torch.linalg.svd(tau, full_matrices=False)
        out[n] = (Vh[:rank].contiguous().half(), (U[:, :rank] * S[:rank]).contiguous().half()); kept += S[:rank].pow(2).sum().item()
    return out, kept / max(tot, 1e-12)


class RoutedModel(nn.Module):
    """forward(input_ids) -> logits. Routing: pass 1 (no deltas) gives the mean hidden state at `layer` over the
    non-pad tokens (right padding with `pad_id`, as in evaluate.py); the router picks one class per sequence; class
    index == n_experts means 'no delta'. pass 2 applies the selected deltas."""

    def __init__(self, shared, factors_per_expert, router_w, router_b, layer, pad_id, mu=None, sd=None):
        super().__init__(); self.m = shared; self.layer = layer; self.pad_id = pad_id; self.n_exp = len(factors_per_expert)
        self.mods = []
        for n, mod in _targets(shared):
            parent = shared.get_submodule(n.rsplit(".", 1)[0]); rl = RoutedLinear(mod, [f[n] for f in factors_per_expert])
            setattr(parent, n.rsplit(".", 1)[1], rl); self.mods.append(rl)
        self.router = nn.Linear(router_w.shape[1], router_w.shape[0]); self.router.weight.data.copy_(router_w); self.router.bias.data.copy_(router_b)
        self.register_buffer("mu", mu if mu is not None else torch.zeros(router_w.shape[1]))
        self.register_buffer("sd", sd if sd is not None else torch.ones(router_w.shape[1]))
        self.last_route = None

    def set_sel(self, sel):
        for r in self.mods: r.sel = sel

    @torch.no_grad()
    def features(self, x):
        self.set_sel(None)
        nonpad = (x != self.pad_id); last = torch.where(nonpad.any(1), x.shape[1] - 1 - nonpad.flip(1).float().argmax(1), torch.zeros_like(x[:, 0]))
        mask = (torch.arange(x.shape[1], device=x.device)[None] <= last[:, None]).float()
        h = self.m(input_ids=x, output_hidden_states=True).hidden_states[self.layer].float()
        f = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return (f - self.mu) / self.sd

    @torch.no_grad()
    def route(self, x):
        cls = self.router(self.features(x)).argmax(-1)
        return torch.where(cls == self.n_exp, torch.full_like(cls, -1), cls)

    def forward(self, input_ids, sel=None):
        sel = self.route(input_ids) if sel is None else sel
        self.last_route = sel.detach().cpu(); self.set_sel(sel)
        try: return self.m(input_ids=input_ids).logits
        finally: self.set_sel(None)


def load_routed(ck, dtype=torch.float32, device="cpu"):
    """Rebuild from a checkpoint written by scripts/gpu/build_routed.py."""
    from transformers import AutoModelForCausalLM
    if ck.get("shared_btx"):  # shared = a task-arithmetic merge (e.g. keep_mlp), rebuilt with the same code as evaluate.py
        from e2d.hf_btx import build_btx
        s = ck["shared_btx"]; shared = build_btx(s["members"], ta_base=s["ta_base"], lam=s.get("lam"), ta_keep=s.get("ta_keep"), lam_mlp=s.get("lam_mlp"), dtype=dtype)
    else: shared = AutoModelForCausalLM.from_pretrained(ck["shared"], dtype=dtype)
    fac = [{n: (None if a is None else a.to(dtype), b.to(dtype)) for n, (a, b) in f.items()} for f in ck["factors"]]
    m = RoutedModel(shared, fac, ck["router_w"], ck["router_b"], ck["layer"], ck["pad_id"], ck.get("mu"), ck.get("sd"))
    return m.to(device).eval()
