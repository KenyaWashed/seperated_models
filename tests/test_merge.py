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


def test_topologies_preserve_init():
    """Every connector topology starts from the same function (the ensemble): masks only restrict training."""
    import torch
    from e2d import GPT, merge_width, topology, topo_mask
    torch.manual_seed(0); S = [GPT(d=16, L=2, h=1, T=8) for _ in range(8)]
    x = torch.randint(0, 256, (2, 8)); big = merge_width(S)
    ens = torch.stack([s(x) for s in S]).mean(0)
    assert (big(x) - ens).abs().max() < 1e-4
    E = {n: sum(map(sum, topology(n, 8))) for n in ("chain", "star", "ring", "rand", "hypercube", "all")}
    assert E == {"chain": 7, "star": 14, "ring": 16, "rand": 16, "hypercube": 24, "all": 56}, E
    w = big.blocks[0].o.weight; M = topo_mask(w, 8, topology("all", 8))
    from e2d import offdiag_mask
    assert torch.equal(M, offdiag_mask(w, 8).bool())  # topo_all == heal_cross masks


if __name__ == "__main__":
    test_topologies_preserve_init(); print("topology test ok")


def test_hetero_merge_is_exact():
    """Experts of different widths (hub d=64 + spokes d=32, same head dim) merge exactly into their ensemble."""
    import torch
    from e2d import GPT, merge_hetero
    torch.manual_seed(0)
    S = [GPT(d=64, L=2, h=4, T=8)] + [GPT(d=32, L=2, h=2, T=8) for _ in range(3)]
    x = torch.randint(0, 256, (2, 8)); big = merge_hetero(S)
    ens = torch.stack([s(x) for s in S]).mean(0); err = (big(x) - ens).abs().max().item()
    assert err < 1e-4, err
    print("ok test_hetero_merge_is_exact", err)


if __name__ == "__main__":
    test_hetero_merge_is_exact()
