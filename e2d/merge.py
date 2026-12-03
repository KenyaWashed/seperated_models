"""Function-preserving Ensemble-to-Dense (E2D) width merge and low-rank connectors."""
import math, os, glob, hashlib, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .model import GPT

def _bd(mats, D_in_each, D_out_each, chunks=1):
    """Block-diagonal assemble of per-model weight matrices. For fused qkv/fc we place blocks
    chunk-wise so that the output layout of the merged layer is [q_all | k_all | v_all]."""
    G = len(mats)
    W = torch.zeros(chunks * G * D_out_each, G * D_in_each)
    for c in range(chunks):
        for g, M in enumerate(mats):
            blk = M[c * D_out_each:(c + 1) * D_out_each]
            W[c * G * D_out_each + g * D_out_each: c * G * D_out_each + (g + 1) * D_out_each,
              g * D_in_each:(g + 1) * D_in_each] = blk
    return W


@torch.no_grad()
def merge_width(smalls):
    """Function-preserving Ensemble-to-Dense merge: G small GPTs (same cfg) -> one GPT of width
    G*d whose output equals the logit-average of the smalls. Returns (model, mask) where mask
    marks the block-diagonal ("expert") parameters for each weight."""
    c = smalls[0].cfg; G, d, L = len(smalls), c["d"], c["L"]
    g0 = c["G"]; de = g0 * d  # inputs may themselves be grouped (hierarchical merge)
    big = GPT(G=G * g0, d=d, L=L, h=c["h"], V=c["V"], T=c["T"])
    cat = lambda ts: torch.cat(ts, -1)
    big.emb.weight.copy_(cat([m.emb.weight for m in smalls]))
    big.pos.copy_(cat([m.pos for m in smalls]))
    big.nf.w.copy_(cat([m.nf.w for m in smalls]))
    big.head.weight.copy_(cat([m.head.weight for m in smalls]) / G)
    for l in range(L):
        B = big.blocks[l]; S = [m.blocks[l] for m in smalls]
        B.n1.w.copy_(cat([s.n1.w for s in S])); B.n2.w.copy_(cat([s.n2.w for s in S]))
        B.qkv.weight.copy_(_bd([s.qkv.weight for s in S], de, de, chunks=3))
        B.o.weight.copy_(_bd([s.o.weight for s in S], de, de))
        B.fc.weight.copy_(_bd([s.fc.weight for s in S], de, 4 * de))
        B.pr.weight.copy_(_bd([s.pr.weight for s in S], 4 * de, de))
    return big


def offdiag_mask(W, G, chunks=1):
    """1 on off-diagonal (cross-group) blocks of a merged weight."""
    out, inp = W.shape; do, di = out // (G * chunks), inp // G
    M = torch.ones_like(W)
    for c in range(chunks):
        for g in range(G):
            M[c * G * do + g * do: c * G * do + (g + 1) * do, g * di:(g + 1) * di] = 0
    return M


class LRLinear(nn.Module):
    """Frozen (block-diagonal) base weight + trainable low-rank delta B@A (B zero-init), so the
    function is unchanged at init. The delta is dense, i.e. it can connect all groups."""
    def __init__(self, base: nn.Linear, r: int):
        super().__init__()
        self.base = base; base.weight.requires_grad_(False)
        o, i = base.weight.shape
        self.A = nn.Parameter(torch.randn(r, i) / math.sqrt(i))
        self.B = nn.Parameter(torch.zeros(o, r))
    def forward(self, x):
        return self.base(x) + (x @ self.A.t()) @ self.B.t()


def add_lowrank(big, r):
    """Freeze all weights of a merged model, attach rank-r connectors to every block linear;
    norms and head stay trainable. Returns list of trainable params."""
    for p_ in big.parameters(): p_.requires_grad_(False)
    for b in big.blocks:
        for n in ("qkv", "o", "fc", "pr"):
            setattr(b, n, LRLinear(getattr(b, n), r))
        b.n1.w.requires_grad_(True); b.n2.w.requires_grad_(True)
    big.nf.w.requires_grad_(True); big.head.weight.requires_grad_(True)
    return [p_ for p_ in big.parameters() if p_.requires_grad]


# ---------------------------------------------------------------- connection topologies
def topology(name, G, seed=0):
    """Adjacency A[i][j] = 1 if expert i may READ expert j (i != j). Names:
    none, all, ring (i<->i+-1), star (hub 0 <-> all), chain (i <- i-1, a directed pipeline),
    hypercube (i <-> i xor 2^b), randK (random graph with as many edges as ring)."""
    import random
    A = [[0] * G for _ in range(G)]
    def e(i, j): A[i][j] = 1
    if name == "all": A = [[int(i != j) for j in range(G)] for i in range(G)]
    elif name == "ring":
        for i in range(G): e(i, (i + 1) % G); e((i + 1) % G, i)
    elif name == "star":
        for i in range(1, G): e(0, i); e(i, 0)
    elif name == "hubin":  # hub 0 reads every other expert (gathers), nobody reads the hub
        for i in range(1, G): e(0, i)
    elif name == "hubout":  # every expert reads hub 0 (broadcast), the hub reads nobody
        for i in range(1, G): e(i, 0)
    elif name == "starring":  # star around hub 0 plus a ring among the spokes 1..G-1
        for i in range(1, G): e(0, i); e(i, 0); j = 1 + (i % (G - 1)); e(i, j); e(j, i)
    elif name == "bistar":  # two hubs (0, 1) <-> every spoke 2..G-1; hubs not linked (2*2*(G-2) edges; G=8: 24)
        for h in (0, 1):
            for i in range(2, G): e(h, i); e(i, h)
    elif name == "inheavy":  # half the experts read 5 others, half read 1 (G=8: 24 edges, in-degree 5/1)
        for i in range(G):
            for o in range(1, (6 if i < G // 2 else 2)): e(i, (i + o) % G)
    elif name == "outheavy":  # transpose of inheavy: in-degree balanced-ish, out-degree concentrated
        for i in range(G):
            for o in range(1, (6 if i < G // 2 else 2)): e((i + o) % G, i)
    elif name == "chain":
        for i in range(1, G): e(i, i - 1)
    elif name == "hypercube":
        b = 1
        while b < G:
            for i in range(G): e(i, i ^ b)
            b *= 2
    elif name == "cycle":  # directed cycle: every expert reads exactly one other (degree 1, regular)
        for i in range(G): e(i, (i - 1) % G)
    elif name.startswith("circ"):  # circulant: reads i+-1 ... i+-k (degree 2k, regular); circ1 == ring
        for i in range(G):
            for o in range(1, int(name[4:]) + 1): e(i, (i + o) % G); e(i, (i - o) % G)
    # ---- well-known graph families (Stage 41) ----
    elif name == "tree":  # binary tree, links both ways: parent (i-1)//2 <-> children 2i+1, 2i+2 (leaves have degree 1)
        for i in range(1, G): p_ = (i - 1) // 2; e(i, p_); e(p_, i)
    elif name == "debruijn":  # binary de Bruijn digraph: i reads 2i, 2i+1 (mod G); in/out-degree 2, diameter log2 G
        for i in range(G):
            for j in ((2 * i) % G, (2 * i + 1) % G):
                if j != i: e(i, j)
    elif name.startswith("smallworld"):  # Watts-Strogatz: circulant +-1,+-2, each edge rewired with p = 0.2 (undirected)
        r = random.Random(3000 + int(name[10:] or 0)); S = set()
        for i in range(G):
            for o in (1, 2):
                j = (i + o) % G
                if r.random() < 0.2:
                    j = r.choice([k for k in range(G) if k != i and (min(i, k), max(i, k)) not in S])
                S.add((min(i, j), max(i, j)))
        for i, j in S: e(i, j); e(j, i)
    elif name.startswith("scalefree"):  # Barabasi-Albert, m = 2 (undirected; hubs emerge by preferential attachment)
        r = random.Random(4000 + int(name[9:] or 0)); S = {(0, 1), (0, 2), (1, 2)}; deg = [2, 2, 2] + [0] * (G - 3)
        for n in range(3, G):
            tg = set()
            while len(tg) < 2: tg.add(r.choices(range(n), weights=deg[:n])[0])
            for t in tg: S.add((t, n)); deg[t] += 1; deg[n] += 1
        for i, j in S: e(i, j); e(j, i)
    elif name.startswith("ringperm"):  # ring over a random permutation of the experts (seed = suffix)
        perm = list(range(G)); random.Random(1000 + int(name[8:] or 0)).shuffle(perm)
        for i in range(G): e(perm[i], perm[(i + 1) % G]); e(perm[(i + 1) % G], perm[i])
    elif name.startswith("reg"):  # random 2-regular digraph: every expert reads 2 and is read by 2 (no ring order)
        r = random.Random(2000 + int(name[3:] or 0))
        while True:
            p_, q_ = list(range(G)), list(range(G)); r.shuffle(p_); r.shuffle(q_)
            if all(p_[i] != i and q_[i] != i and p_[i] != q_[i] for i in range(G)): break
        for i in range(G): e(i, p_[i]); e(i, q_[i])
    elif name.startswith("rand"):  # rand, rand1, rand2, ... (suffix = graph seed)
        n = sum(map(sum, topology("ring", G))); r = random.Random(seed + (int(name[4:]) * 1000 if name[4:] else 0))
        pairs = [(i, j) for i in range(G) for j in range(G) if i != j]
        for i, j in r.sample(pairs, n): e(i, j)
    elif name != "none": raise ValueError(name)
    return A


def topo_mask(W, G, A, chunks=1):
    """Bool mask of the connector blocks allowed by adjacency A (block row = reading expert)."""
    out, inp = W.shape; do, di = out // (G * chunks), inp // G
    M = torch.zeros_like(W, dtype=torch.bool)
    for c in range(chunks):
        for i in range(G):
            for j in range(G):
                if A[i][j]: M[c * G * do + i * do: c * G * do + (i + 1) * do, j * di:(j + 1) * di] = True
    return M


# ---------------------------------------------------------------- heterogeneous (unequal-width) merge
def _bd_sizes(mats, ins, outs, chunks=1):
    """Block-diagonal assembly with per-group input widths `ins` and output widths `outs`."""
    W = torch.zeros(chunks * sum(outs), sum(ins)); oi = [0]
    for o in outs: oi.append(oi[-1] + o)
    ii = [0]
    for i in ins: ii.append(ii[-1] + i)
    for c in range(chunks):
        for g, M in enumerate(mats):
            W[c * sum(outs) + oi[g]: c * sum(outs) + oi[g + 1], ii[g]:ii[g + 1]] = M[c * outs[g]:(c + 1) * outs[g]]
    return W


@torch.no_grad()
def merge_hetero(smalls):
    """Exact E2D merge of experts with DIFFERENT widths (same depth, vocab, context and head dim).
    The merged model equals the logit ensemble at init, exactly as in merge_width."""
    c0 = smalls[0].cfg; sz = [m.cfg["d"] for m in smalls]; hd = c0["d"] // c0["h"]
    assert all(m.cfg["d"] // m.cfg["h"] == hd and m.cfg["L"] == c0["L"] for m in smalls)
    big = GPT(d=hd, h=1, L=c0["L"], V=c0["V"], T=c0["T"], sizes=sz); G = len(smalls)
    cat = lambda ts: torch.cat(ts, -1)
    big.emb.weight.copy_(cat([m.emb.weight for m in smalls])); big.pos.copy_(cat([m.pos for m in smalls]))
    big.nf.w.copy_(cat([m.nf.w for m in smalls])); big.head.weight.copy_(cat([m.head.weight for m in smalls]) / G)
    for l in range(c0["L"]):
        B = big.blocks[l]; S = [m.blocks[l] for m in smalls]
        B.n1.w.copy_(cat([s.n1.w for s in S])); B.n2.w.copy_(cat([s.n2.w for s in S]))
        B.qkv.weight.copy_(_bd_sizes([s.qkv.weight for s in S], sz, sz, 3))
        B.o.weight.copy_(_bd_sizes([s.o.weight for s in S], sz, sz))
        B.fc.weight.copy_(_bd_sizes([s.fc.weight for s in S], sz, [4 * x for x in sz]))
        B.pr.weight.copy_(_bd_sizes([s.pr.weight for s in S], [4 * x for x in sz], sz))
    return big


def topo_mask_sizes(W, A, ins, outs, chunks=1):
    """Connector mask for heterogeneous groups (block (i<-j) allowed iff A[i][j])."""
    M = torch.zeros_like(W, dtype=torch.bool); oi, ii = [0], [0]
    for o in outs: oi.append(oi[-1] + o)
    for i in ins: ii.append(ii[-1] + i)
    for c in range(chunks):
        for a in range(len(A)):
            for b in range(len(A)):
                if A[a][b]: M[c * sum(outs) + oi[a]: c * sum(outs) + oi[a + 1], ii[b]:ii[b + 1]] = True
    return M


@torch.no_grad()
def insert_expert(big, s, j, G):
    """Hot-swap: write small model `s` into expert slot j of a width-merged model (inverse of merge_width for one group).
    Connectors (off-diagonal blocks, bus A/B) are left untouched, so the swapped-in expert is read through the
    connectors healed for its predecessor."""
    d = s.cfg["d"]; sl = slice(j * d, (j + 1) * d)
    big.emb.weight[:, sl] = s.emb.weight; big.pos[:, sl] = s.pos; big.nf.w[sl] = s.nf.w
    big.head.weight[:, sl] = s.head.weight / G
    for B, S in zip(big.blocks, s.blocks):
        B.n1.w[sl] = S.n1.w; B.n2.w[sl] = S.n2.w
        for c in range(3): B.qkv.weight[c * G * d + j * d:c * G * d + (j + 1) * d, sl] = S.qkv.weight[c * d:(c + 1) * d]
        B.o.weight[sl, sl] = S.o.weight
        B.fc.weight[j * 4 * d:(j + 1) * 4 * d, sl] = S.fc.weight
        B.pr.weight[sl, j * 4 * d:(j + 1) * 4 * d] = S.pr.weight
