"""Dense-to-Topology (D2T): decompose a pretrained transformer's MLPs into K modules wired by a topology.

The residual stream is split into K groups by ONE permutation shared by all layers, and each layer's MLP neurons into
K groups. Module g owns its neuron group. Its gate/up rows read residual group c only if Al[g][c], where Al = A + I.
Its down columns write residual group c only if Al[c][g]. Every other block is removed. The kept fraction of MLP weights
is (K + #edges) / K^2.

The split maximises the activation-weighted mass that survives (Wanda-style importance w^2 * E[x^2]), found by
alternating balanced assignments of neurons and residual dimensions. All tensors are torch, so this works for any
HF LLaMA/Qwen-style model whose layers expose `mlp.gate_proj`, `mlp.up_proj` and `mlp.down_proj`.
"""
import torch


def mlps(model):
    return [l.mlp for l in model.model.layers]


@torch.no_grad()
def calib_stats(model, batches):
    """Mean squared MLP input per residual dim (ex2[l]: D) and per neuron at the down projection (eh2[l]: I)."""
    ex2 = [None] * len(mlps(model)); eh2 = [None] * len(ex2); n = [0]
    hs = []
    for l, m in enumerate(mlps(model)):
        def f_in(mod, a, l=l):
            x = a[0].float().pow(2).reshape(-1, a[0].shape[-1]).sum(0); ex2[l] = x if ex2[l] is None else ex2[l] + x
        def f_dn(mod, a, l=l):
            x = a[0].float().pow(2).reshape(-1, a[0].shape[-1]).sum(0); eh2[l] = x if eh2[l] is None else eh2[l] + x
        hs += [m.gate_proj.register_forward_pre_hook(f_in), m.down_proj.register_forward_pre_hook(f_dn)]
    for x in batches: model(x); n[0] += x.numel()
    for h in hs: h.remove()
    return [e / n[0] for e in ex2], [e / n[0] for e in eh2]


def importance(model, ex2, eh2):
    """Per layer: Sup (I x D) importance of gate+up weights, Sdn (D x I) importance of down weights."""
    out = []
    for m, a, b in zip(mlps(model), ex2, eh2):
        Sup = (m.gate_proj.weight.float().pow(2) + m.up_proj.weight.float().pow(2)) * a[None, :]
        Sdn = m.down_proj.weight.float().pow(2) * b[None, :]
        out.append((Sup, Sdn))
    return out


def balanced_assign(S, K):
    """Assign N items to K groups of equal size (N/K), greedily by confidence margin. S: N x K scores."""
    N = S.shape[0]; cap = [N // K + (1 if g < N % K else 0) for g in range(K)]
    top2 = S.topk(min(2, K), dim=1).values; margin = top2[:, 0] - (top2[:, 1] if K > 1 else 0)
    pref = S.argsort(dim=1, descending=True); out = torch.empty(N, dtype=torch.long)
    for i in margin.argsort(descending=True).tolist():
        for g in pref[i].tolist():
            if cap[g]: out[i] = g; cap[g] -= 1; break
    return out


def onehot(r, K):
    return torch.nn.functional.one_hot(r, K).float()


def decompose(imp, K, A, iters=4, seed=0, random_split=False):
    """Return (rD: D-vector of residual groups, rI: list of I-vectors of neuron groups, kept mass fraction)."""
    Al = torch.tensor(A, dtype=torch.float) + torch.eye(K)
    D = imp[0][0].shape[1]; g = torch.Generator().manual_seed(seed)
    rD = torch.randperm(D, generator=g) % K
    if random_split:
        return rD, [torch.randperm(Sup.shape[0], generator=g) % K for Sup, _ in imp], None
    for it in range(iters):
        rI = []
        for Sup, Sdn in imp:  # neurons given residual groups
            Mup, Mdn = Sup @ onehot(rD, K), Sdn.T @ onehot(rD, K)      # I x K mass per residual group
            rI.append(balanced_assign(Mup @ Al.T + Mdn @ Al, K))
        Sr = torch.zeros(D, K)
        for (Sup, Sdn), r in zip(imp, rI):  # residual dims given neuron groups
            Sr += (Sup.T @ onehot(r, K)) @ Al + (Sdn @ onehot(r, K)) @ Al.T
        rD = balanced_assign(Sr, K)
    kept = sum(((Sup * Al[r][:, rD]).sum() + (Sdn * Al[rD][:, r]).sum()).item() for (Sup, Sdn), r in zip(imp, rI))
    total = sum((Sup.sum() + Sdn.sum()).item() for Sup, Sdn in imp)
    return rD, rI, kept / total


def hub_dims(imp, n):
    """The n residual dimensions with the largest total importance (massive-activation / outlier dims)."""
    if not n: return None
    tot = sum(Sup.sum(0) + Sdn.sum(1) for Sup, Sdn in imp); return tot.topk(n).indices


def masks_topology(rD, rI, K, A, hub=None):
    """gate, up (I x D) and down (D x I) masks. Optional HUB: residual dims every module reads and writes (a shared bus)."""
    Al = (torch.tensor(A, dtype=torch.float) + torch.eye(K)) > 0; out = []
    for r in rI:
        mg, md = Al[r][:, rD].clone(), Al[rD][:, r].clone()
        if hub is not None: mg[:, hub] = True; md[hub, :] = True
        out.append((mg, mg, md))
    return out


def masks_width(imp, frac):
    """Structured width pruning baseline: keep the top `frac` of neurons per layer by importance."""
    out = []
    for Sup, Sdn in imp:
        s = Sup.sum(1) + Sdn.sum(0); keep = torch.zeros_like(s, dtype=torch.bool)
        keep[s.topk(int(round(frac * len(s)))).indices] = True
        out.append((keep[:, None].expand_as(Sup), keep[:, None].expand_as(Sup), keep[None, :].expand_as(Sdn)))
    return out


@torch.no_grad()
def apply_masks(model, masks):
    for m, (mg, mu, md) in zip(mlps(model), masks):
        m.gate_proj.weight.mul_(mg.to(m.gate_proj.weight.dtype)); m.up_proj.weight.mul_(mu.to(m.up_proj.weight.dtype))
        m.down_proj.weight.mul_(md.to(m.down_proj.weight.dtype))
    return sum(int(a.sum() + b.sum() + c.sum()) for a, b, c in masks)


@torch.no_grad()
def rotate_pca(model, batches):
    """Rotate the residual stream of a LLaMA/Qwen-style model by the PCA basis Q of its activations (exact:
    RMSNorm weights are folded into the next linears; ||Qx|| = ||x||). After this, residual dim 0 carries the most
    energy. Unties the LM head from the embeddings. Returns the eigenvalues (energy per new dim)."""
    m = model.model; dev = m.embed_tokens.weight.device
    if model.lm_head.weight is m.embed_tokens.weight or model.config.tie_word_embeddings:
        model.lm_head.weight = torch.nn.Parameter(m.embed_tokens.weight.detach().clone()); model.config.tie_word_embeddings = False
    for l in m.layers:  # fold norm weights
        g = l.input_layernorm.weight.data.clone()
        for lin in (l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj): lin.weight.data.mul_(g[None, :])
        l.input_layernorm.weight.data.fill_(1.0)
        g = l.post_attention_layernorm.weight.data.clone()
        for lin in (l.mlp.gate_proj, l.mlp.up_proj): lin.weight.data.mul_(g[None, :])
        l.post_attention_layernorm.weight.data.fill_(1.0)
    model.lm_head.weight.data.mul_(m.norm.weight.data[None, :]); m.norm.weight.data.fill_(1.0)
    D = m.embed_tokens.weight.shape[1]; cov = torch.zeros(D, D, dtype=torch.float64)
    def acc(mod, a):
        x = a[0].reshape(-1, D).double(); cov.add_(x.T @ x)  # returns None: do not replace the inputs
    hs = [l.register_forward_pre_hook(acc) for l in m.layers] + [m.norm.register_forward_pre_hook(acc)]
    for x in batches: model(x)
    for h in hs: h.remove()
    ev, Q = torch.linalg.eigh(cov); ev, Q = ev.flip(0), Q.flip(1).float()  # descending energy
    m.embed_tokens.weight.data = m.embed_tokens.weight.data @ Q
    for l in m.layers:
        for lin in (l.self_attn.q_proj, l.self_attn.k_proj, l.self_attn.v_proj, l.mlp.gate_proj, l.mlp.up_proj): lin.weight.data = lin.weight.data @ Q
        for lin in (l.self_attn.o_proj, l.mlp.down_proj): lin.weight.data = Q.T @ lin.weight.data
    model.lm_head.weight.data = model.lm_head.weight.data @ Q
    return ev
