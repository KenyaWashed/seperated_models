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


def _ties(taus, k=0.2):
    """TIES-merging (Yadav et al. 2023): trim each task vector to its top-k magnitudes, elect the sign by total mass,
    average only the entries that agree with it."""
    tr = []
    for t in taus:
        f = t.flatten(); n = max(1, int(k * f.numel())); th = f.abs().kthvalue(f.numel() - n + 1).values
        tr.append(t * (t.abs() >= th))
    T = torch.stack(tr); sg = torch.sign(T.sum(0)); agree = (torch.sign(T) == sg) & (T != 0)
    return (T * agree).sum(0) / agree.sum(0).clamp(min=1)


def _tsv(taus):
    """Task-Singular-Vector merge (Gargiulo et al. 2025): keep each task's top 1/N singular directions, then
    orthogonalise the concatenated bases (U, V) to remove interference; 1-D tensors are averaged."""
    if taus[0].dim() != 2: return sum(taus) / len(taus)
    N = len(taus); r = max(1, min(taus[0].shape) // N); Us, Ss, Vs = [], [], []
    for t in taus:
        U, S, Vh = torch.linalg.svd(t, full_matrices=False); Us.append(U[:, :r]); Ss.append(S[:r]); Vs.append(Vh[:r].T)
    U, S, V = torch.cat(Us, 1), torch.cat(Ss), torch.cat(Vs, 1)
    P, _, Qh = torch.linalg.svd(U, full_matrices=False); Uo = P @ Qh
    P, _, Qh = torch.linalg.svd(V, full_matrices=False); Vo = P @ Qh
    return (Uo * S) @ Vo.T


def build_btx(names, top_k=None, dtype=torch.float32, soup_mlp=False, ta_base=None, lam=None, merge="ta", ties_k=0.2, ta_keep=None, lam_mlp=None, mlp_density=None, fishers=None, fisher_base=None, fisher_wb=1.0, fisher_s=1.0):
    """ta_base + lam: TASK ARITHMETIC, one dense model theta = base + sum_i lam_i (theta_i - base) (lam scalar or list;
    lam = 1/N is the plain soup). ta_keep: regex; matching parameters stay at the base (no task vector). lam_mlp: separate per-expert lam for MLP weights. mlp_density: keep only this fraction of each MLP task vector's
    entries (largest magnitude), as in Localize-and-Stitch / TALL masks.
    merge='fisher': theta = base + s * sum_i F_i tau_i / (sum_j F_j + wb * F_base) (fishers: one fisher.pt per member,
    fisher_base: the base's; s=1, wb=1 is plain Fisher merging of base + experts). Otherwise BTX (or the soup with soup_mlp=True)."""
    from transformers import AutoModelForCausalLM
    ms = [AutoModelForCausalLM.from_pretrained(n, dtype=dtype) for n in names]
    if ta_base is not None:
        b = AutoModelForCausalLM.from_pretrained(ta_base, dtype=dtype); sb = b.state_dict(); sds = [m.state_dict() for m in ms]
        ls = lam if isinstance(lam, (list, tuple)) else [lam] * len(ms); new = {}
        import re
        FS = [torch.load(f_, map_location='cpu') for f_ in fishers] if merge == 'fisher' else None
        FB = torch.load(fisher_base, map_location='cpu') if (merge == 'fisher' and fisher_base) else None
        for k in sb:
            if ta_keep and re.search(ta_keep, k): new[k] = sb[k]; continue
            taus = [sd[k].float() - sb[k].float() for sd in sds]
            if mlp_density and ('.mlp.' in k or '.feed_forward.' in k) and taus[0].numel() > 1:
                taus = [t * (t.abs() >= t.abs().flatten().kthvalue(max(1, int((1 - mlp_density) * t.numel()))).values) for t in taus]
            if merge == "fisher":
                fk = lambda D_: D_.get(k, D_.get("model.embed_tokens.weight") if k == "lm_head.weight" else None)  # tied head
                Fi = [fk(D_).float() if fk(D_) is not None else torch.ones_like(sb[k], dtype=torch.float32) for D_ in FS]; den = sum(Fi) + 1e-8
                if FB is not None: den = den + fisher_wb * (fk(FB).float() if fk(FB) is not None else torch.ones_like(den))
                new[k] = (sb[k].float() + fisher_s * sum(f_ * t for f_, t in zip(Fi, taus)) / den).to(dtype); continue
            if merge == "ties": d = ls[0] * _ties(taus, ties_k)
            elif merge == "tsv": d = ls[0] * _tsv(taus)
            else: d = sum(l_ * t for l_, t in zip(lam_mlp if (lam_mlp is not None and ('.mlp.' in k or '.feed_forward.' in k)) else ls, taus))
            new[k] = (sb[k].float() + d).to(dtype)
        b.load_state_dict(new); return b
    mlps0 = [copy.deepcopy(l.mlp) for l in ms[0].model.layers]  # member 0's own MLPs, before averaging overwrites them
    base = ms[0]; sds = [m.state_dict() for m in ms]
    avg = {k: sum(sd[k].float() for sd in sds).div(len(sds)).to(dtype) for k in sds[0]}
    base.load_state_dict(avg)  # MLP weights also averaged here; replaced below unless soup_mlp
    if not soup_mlp:
        d = base.config.hidden_size
        for li, layer in enumerate(base.model.layers):
            layer.mlp = MoEMLP([mlps0[li]] + [m.model.layers[li].mlp for m in ms[1:]], d, top_k or len(ms))
    return base
