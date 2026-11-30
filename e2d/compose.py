"""Non-width ARRANGEMENTS of independently trained experts (for the topology study).
Both modules are function-preserving at init with respect to a simple reference:
  Router : token-level mixture of the experts' next-token distributions (BTX/MoE-style "simple joining");
           router weights zero-init -> uniform mixture (= probability ensemble).
  Stack  : experts in SERIES; expert k's input stream receives a zero-init linear bridge from expert k-1's
           final hidden state -> at init equals the last expert alone.
forward(x) returns (log-)logits so e2d.train/evaluate work unchanged."""
import torch, torch.nn as nn, torch.nn.functional as F


class Router(nn.Module):
    def __init__(self, experts, train_experts=False):
        super().__init__()
        self.E = nn.ModuleList(experts); d = experts[0].cfg["d"]
        for p in self.E.parameters(): p.requires_grad_(train_experts)
        self.r = nn.Linear(len(experts) * d, len(experts)); nn.init.zeros_(self.r.weight); nn.init.zeros_(self.r.bias)

    def forward(self, x, y=None):
        H = [e.hidden(x) for e in self.E]
        lp = torch.stack([F.log_softmax(e.head(h), -1) for e, h in zip(self.E, H)], -2)  # B,T,K,V
        w = F.log_softmax(self.r(torch.cat(H, -1)), -1)                                    # B,T,K
        out = torch.logsumexp(lp + w[..., None], -2)
        if y is None: return out
        return F.nll_loss(out.view(-1, out.size(-1)), y.view(-1))


class Stack(nn.Module):
    def __init__(self, experts, train_experts=False):
        super().__init__()
        self.E = nn.ModuleList(experts); d = experts[0].cfg["d"]
        for p in self.E.parameters(): p.requires_grad_(train_experts)
        self.bridge = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in experts[1:]])
        for b in self.bridge: nn.init.zeros_(b.weight)
        for e in self.E: e.nf.w.requires_grad_(True)
        self.E[-1].head.weight.requires_grad_(True)

    def forward(self, x, y=None):
        h = None
        for k, e in enumerate(self.E):
            z = e.emb(x) + e.pos[: x.shape[1]]
            if h is not None: z = z + self.bridge[k - 1](self.E[k - 1].nf(h))  # read previous expert's normalised output
            for b in e.blocks: z = b(z)
            h = z
        logits = self.E[-1].head(self.E[-1].nf(h))
        if y is None: return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
