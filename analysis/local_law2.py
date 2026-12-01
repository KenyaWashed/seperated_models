"""Stage 37c: local law + TWO-HOP term. Expert i's effective sources = direct d_in(i) + beta * h2(i), where h2(i) counts
experts reachable in exactly two read-hops (i <- j <- k, k not i, not already read directly). beta = 0 recovers the
additive law. Fit (a, alpha, beta) on s4_K8; zero-shot test on s33_role_K8 (generalist hub) and s4_T6000 (K=4)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analysis.local_law import data  # noqa: E402


def two_hop(A):
    A = (np.array(A) > 0).astype(int); K = len(A); R2 = (A @ A > 0).astype(int); np.fill_diagonal(R2, 0)
    return (R2 * (1 - A)).sum(1)


def g_pred(X, a, al, be, K):
    def raw(din, dout, h2): return np.mean(al * np.exp(-a * (din + be * h2)) + (1 - al) * np.exp(-a * dout))
    full = np.ones((K, K)) - np.eye(K); p1 = raw(full.sum(1), full.sum(0), np.zeros(K))
    return np.array([(raw(din, dout, h2) - p1) / (1 - p1) for din, dout, h2 in X])


def prep(run, K):
    out = []
    for m, din, dout, g in data(run, K):
        from analysis.spectral_law import adj_of; import json as _j
        r = _j.load(open(f"results/{run}/res.json")); out.append((m, (din, dout, two_hop(adj_of(r, m, K))), g))
    return out


if __name__ == "__main__":
    tr = prep("s4_K8", 8); y = np.array([g for *_, g in tr]); X = [x for _, x, _ in tr]; best = None
    for a in np.linspace(0.1, 1.5, 57):
        for al in np.linspace(0.3, 1, 36):
            for be in np.linspace(0, 1, 21):
                e = ((g_pred(X, a, al, be, 8) - y) ** 2).sum()
                if best is None or e < best[0]: best = (e, a, al, be)
    _, a, al, be = best; print(f"fit: a={a:.3f} alpha={al:.2f} beta={be:.2f}")
    out = {"a": a, "alpha": al, "beta": be}
    for run, K in (("s4_K8", 8), ("s33_role_K8", 8), ("s4_T6000", 4)):
        D = prep(run, K); y = np.array([g for *_, g in D]); p = g_pred([x for _, x, _ in D], a, al, be, K)
        r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(); out[run] = r2
        worst = sorted(zip([m for m, *_ in D], y, p), key=lambda t: -abs(t[1] - t[2]))[:3]
        print(f"{run}: R2 {r2:.3f}; largest residuals " + ", ".join(f"{m} {yy:.3f}/{pp:.3f}" for m, yy, pp in worst))
    json.dump(out, open("results/s37_spectral/local_law2.json", "w"), indent=1)
