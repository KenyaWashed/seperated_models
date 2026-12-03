"""Bus connectors: composition whose cost is LINEAR in the number of experts K.

Pairwise connectors (topologies) cost one d x d block per directed edge, so K^2 for all-to-all. A bus replaces them with
one shared low-rank channel per merged linear: every expert j WRITES z_j = A_j x_j (rank r), and every expert i READS
y_i += B_i (sum_{j != i} z_j). Every expert reads every other (in the local degree law, d_in = d_out = K - 1) through an
r-dimensional channel: a virtual hub that is not itself an expert. Cost K * r * (d_in + chunks * d_out) per linear.
B = 0 at init, so the merged model is still exactly the ensemble.
"""
import torch
import torch.nn as nn


class BusLinear(nn.Module):
    def __init__(self, lin, K, r, chunks=1, mean=False):
        super().__init__(); self.lin, self.K, self.r, self.c = lin, K, r, chunks
        self.scale = (K - 1) ** -0.5 if mean == "sqrt" else (1.0 / (K - 1) if mean else 1.0)  # mean: average of the others; sqrt: 1/sqrt(K-1)
        if mean == "mup": self.scale = 20.0 / ((K - 1) * r) ** 0.5  # muP-style: Adam's effective step ~ scale*sqrt((K-1)r) held at ~20
        self.din, self.dout = lin.in_features // K, lin.out_features // (K * chunks)
        self.A = nn.Parameter(torch.randn(K, r, self.din) / self.din ** 0.5)
        self.B = nn.Parameter(torch.zeros(chunks, K, self.dout, r))

    @property
    def weight(self):  # so code that inspects .weight (masks, counts) still sees the frozen merged weight
        return self.lin.weight

    def forward(self, x):
        y = self.lin(x); s = x.shape[:-1]
        zk = torch.einsum("...kd,krd->...kr", x.view(*s, self.K, self.din), self.A)  # each expert writes
        zc = (zk.sum(-2, keepdim=True) - zk) * self.scale                            # each reads the others' sum (or mean)
        return y + torch.einsum("...kr,ckor->...cko", zc, self.B).reshape(*s, -1)


def add_bus(big, K, r, mean=False):
    """Wrap every q/k/v, o, fc, pr of a merged e2d GPT. Returns the bus parameters."""
    ps = []
    for b in big.blocks:
        for n, ch in (("qkv", 3), ("o", 1), ("fc", 1), ("pr", 1)):
            m = BusLinear(getattr(b, n), K, r, ch, mean); setattr(b, n, m); ps += [m.A, m.B]
    return ps


class AttnBusLinear(BusLinear):
    """Attention bus = a per-token DYNAMIC topology. Expert i reads sum_{j != i} w_ij(x) v_j with
    w_i. = softmax_j(q_i . k_j / sqrt(r)), q_i = Q_i x_i, k_j = Kk_j x_j, v_j = A_j x_j (all rank r). B = 0: exact at init.
    The adjacency is no longer fixed: each token chooses which experts each expert listens to."""
    def __init__(self, lin, K, r, chunks=1):
        super().__init__(lin, K, r, chunks)
        self.Q = nn.Parameter(torch.randn(K, r, self.din) / self.din ** 0.5)
        self.Kk = nn.Parameter(torch.randn(K, r, self.din) / self.din ** 0.5)
        self.register_buffer("off", (1 - torch.eye(K)).bool())

    def forward(self, x):
        y = self.lin(x); s = x.shape[:-1]; xg = x.view(*s, self.K, self.din)
        v = torch.einsum("...kd,krd->...kr", xg, self.A)
        q = torch.einsum("...kd,krd->...kr", xg, self.Q); k = torch.einsum("...kd,krd->...kr", xg, self.Kk)
        w = torch.einsum("...ir,...jr->...ij", q, k).div(self.r ** 0.5).masked_fill(~self.off, float("-inf")).softmax(-1)
        z = torch.einsum("...ij,...jr->...ir", w, v) * (self.K - 1)  # same scale as the uniform bus sum
        return y + torch.einsum("...kr,ckor->...cko", z, self.B).reshape(*s, -1)


def add_attn_bus(big, K, r):
    ps = []
    for b in big.blocks:
        for n, ch in (("qkv", 3), ("o", 1), ("fc", 1), ("pr", 1)):
            m = AttnBusLinear(getattr(b, n), K, r, ch); setattr(b, n, m); ps += [m.A, m.B, m.Q, m.Kk]
    return ps
