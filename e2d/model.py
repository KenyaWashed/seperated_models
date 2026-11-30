"""GroupedGPT: width G*d, per-group RMSNorm, group-aligned heads. G=1 is a standard pre-norm GPT."""
import math, os, glob, hashlib, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupRMSNorm(nn.Module):
    def __init__(self, groups, d, sizes=None):
        super().__init__(); self.g, self.d, self.sizes = groups, d, sizes
        self.w = nn.Parameter(torch.ones(sum(sizes) if sizes else groups * d))
    def forward(self, x):
        if self.sizes:  # heterogeneous groups (unequal widths)
            return torch.cat([t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6)
                              for t in x.split(self.sizes, -1)], -1) * self.w
        s = x.shape
        x = x.view(*s[:-1], self.g, self.d)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x.view(s) * self.w


class Block(nn.Module):
    def __init__(self, G, d, h, sizes=None):
        super().__init__()
        D = sum(sizes) if sizes else G * d; self.G, self.d, self.h = G, d, h  # h heads per group of width d
        self.hd = d // h  # head dim (shared by all groups, also heterogeneous ones)
        self.n1, self.n2 = GroupRMSNorm(G, d, sizes), GroupRMSNorm(G, d, sizes)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.fc = nn.Linear(D, 4 * D, bias=False)
        self.pr = nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).split(D, -1)
        hd = self.hd; nh = D // hd
        q, k, v = (t.view(B, T, nh, hd).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.pr(F.gelu(self.fc(self.n2(x))))


class GPT(nn.Module):
    def __init__(self, G=1, d=128, L=4, h=4, V=256, T=128, sizes=None):
        """sizes: optional list of per-group widths (heterogeneous groups); head dim stays d // h."""
        super().__init__()
        self.cfg = dict(G=G, d=d, L=L, h=h, V=V, T=T)
        if sizes: self.cfg["sizes"] = list(sizes); G = len(sizes)
        D = sum(sizes) if sizes else G * d
        self.emb = nn.Embedding(V, D); self.pos = nn.Parameter(torch.zeros(T, D))
        self.blocks = nn.ModuleList([Block(G, d, h, sizes) for _ in range(L)])
        self.nf = GroupRMSNorm(G, d, sizes)
        self.head = nn.Linear(D, V, bias=False)
        self.apply(self._init)
        for b in self.blocks:
            for lin in (b.o, b.pr):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * L))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def set_loops(self, R):
        """Depth recurrence (HRM-style weight reuse): run the block stack R times. Extra passes are gated per layer by
        zero-initialised scalars, x <- x + g * (block(x) - x), so the function is unchanged at initialisation."""
        self.loops = R; self.loop_gate = nn.Parameter(torch.zeros(max(R - 1, 0), len(self.blocks)))

    def hidden(self, idx):
        x = self.emb(idx) + self.pos[: idx.shape[1]]
        for b in self.blocks: x = b(x)
        for r in range(getattr(self, "loops", 1) - 1):
            for li, b in enumerate(self.blocks): x = x + self.loop_gate[r, li] * (b(x) - x)
        return self.nf(x)

    def forward(self, idx, y=None):
        logits = self.head(self.hidden(idx))
        if y is None: return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

    def nparams(self): return sum(p.numel() for p in self.parameters())
