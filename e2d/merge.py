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
