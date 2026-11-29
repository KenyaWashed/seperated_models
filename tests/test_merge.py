"""Exactness tests for the E2D merge (run: python -m pytest tests/ or python tests/test_merge.py)."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2d import GPT, merge_width, add_lowrank


def _perturbed(n, **cfg):
    ms = [GPT(**cfg) for _ in range(n)]
    for m in ms:
        for p in m.parameters():
            p.data += 0.05 * torch.randn_like(p)
    return ms


def test_flat_merge_equals_logit_ensemble():
    torch.manual_seed(0)
    S = _perturbed(4, d=32, L=2, h=2, T=16); x = torch.randint(0, 256, (2, 16))
    assert (merge_width(S)(x) - sum(m(x) for m in S) / 4).abs().max() < 1e-5


def test_hierarchical_merge_is_exact():
    torch.manual_seed(1)
    S = _perturbed(4, d=32, L=2, h=2, T=16); A, B = merge_width(S[:2]), merge_width(S[2:])
    for m in (A, B):  # simulate healing: dense (non-block-diagonal) weights
        for p in m.parameters():
            p.data += 0.01 * torch.randn_like(p)
    x = torch.randint(0, 256, (2, 16))
    assert (merge_width([A, B])(x) - (A(x) + B(x)) / 2).abs().max() < 1e-5


def test_lowrank_connectors_preserve_function_at_init():
    torch.manual_seed(2)
    S = _perturbed(2, d=32, L=2, h=2, T=16); big = merge_width(S); x = torch.randint(0, 256, (2, 16))
    y0 = big(x); add_lowrank(big, 4)
    assert (big(x) - y0).abs().max() < 1e-6


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"): f(); print("ok", k)
