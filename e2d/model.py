"""GroupedGPT: width G*d, per-group RMSNorm, group-aligned heads. G=1 is a standard pre-norm GPT."""
import math, os, glob, hashlib, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class GroupRMSNorm(nn.Module):
    def __init__(self, groups, d):
        super().__init__(); self.g, self.d = groups, d
        self.w = nn.Parameter(torch.ones(groups * d))
    def forward(self, x):
        s = x.shape
        x = x.view(*s[:-1], self.g, self.d)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x.view(s) * self.w


class Block(nn.Module):
    def __init__(self, G, d, h):
        super().__init__()
        D = G * d; self.G, self.d, self.h = G, d, h  # h heads per group
        self.n1, self.n2 = GroupRMSNorm(G, d), GroupRMSNorm(G, d)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.fc = nn.Linear(D, 4 * D, bias=False)
        self.pr = nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).split(D, -1)
        nh = self.G * self.h; hd = D // nh
        q, k, v = (t.view(B, T, nh, hd).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.pr(F.gelu(self.fc(self.n2(x))))


class GPT(nn.Module):
    def __init__(self, G=1, d=128, L=4, h=4, V=256, T=128):
        super().__init__()
        self.cfg = dict(G=G, d=d, L=L, h=h, V=V, T=T)
        D = G * d
        self.emb = nn.Embedding(V, D); self.pos = nn.Parameter(torch.zeros(T, D))
        self.blocks = nn.ModuleList([Block(G, d, h) for _ in range(L)])
        self.nf = GroupRMSNorm(G, d)
        self.head = nn.Linear(D, V, bias=False)
        self.apply(self._init)
        for b in self.blocks:
            for lin in (b.o, b.pr):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * L))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def hidden(self, idx):
        x = self.emb(idx) + self.pos[: idx.shape[1]]
        for b in self.blocks: x = b(x)
        return self.nf(x)

    def forward(self, idx, y=None):
        logits = self.head(self.hidden(idx))
        if y is None: return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

    def nparams(self): return sum(p.numel() for p in self.parameters())
