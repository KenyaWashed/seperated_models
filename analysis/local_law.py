"""Stage 37b: LOCAL additive degree law. Each expert's remaining error decays with the number of experts it reads
(d_in) and the number that read it (d_out):  gap(A) = (1/K) sum_i [ alpha e^{-a d_in(i)} + (1-alpha) e^{-a d_out(i)} ].
gap(none) = 1 by construction. Since x -> e^{-a x} is convex, Jensen gives: for a fixed edge count, the gap is
minimised when all in- and out-degrees are equal (degree-balanced graphs), which is the Stage 32 finding.
Fit (a, alpha) on K=8 (s4_K8), test zero-shot on K=4 (s4_T6000) and the generalist-hub run (s33_role_K8)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from analysis.spectral_law import adj_of, fin  # noqa: E402


def data(run, K):
    r = json.load(open(f"results/{run}/res.json")); b0, b1 = fin(r["topo_none"]), fin(r["topo_all"])
    ms = [m for m in r if m.startswith("topo_") and "@L" not in m and "learnL" not in m and not any(m.endswith(s) for s in ("_adj", "_score", "_dense", "_params", "_edges", "_trainable", "_connector_params"))]
    X = []
    for m in ms:
        A = np.array(adj_of(r, m, K), float); X.append((m, A.sum(1), A.sum(0), (fin(r[m]) - b0) / (b0 - b1) + 1))  # gap rel. to none->all
    return X


def pred(X, a, al):
    return np.array([np.mean(al * np.exp(-a * din) + (1 - al) * np.exp(-a * dout)) for _, din, dout, _ in X])


def norm_pred(X, a, al, K):  # rescale so none -> 1 and all-to-all -> 0, exactly like the measured gap
    p1 = al * np.exp(-a * (K - 1)) + (1 - al) * np.exp(-a * (K - 1)); return (pred(X, a, al) - p1) / (1 - p1)


if __name__ == "__main__":
    tr = data("s4_K8", 8); y = np.array([g for *_, g in tr]); best = None
    for a in np.linspace(0.05, 2, 196):
        for al in np.linspace(0, 1, 101):
            e = ((norm_pred(tr, a, al, 8) - y) ** 2).sum()
            if best is None or e < best[0]: best = (e, a, al)
    _, a, al = best; out = {"a": a, "alpha": al}
    for run, K in (("s4_K8", 8), ("s4_T6000", 4), ("s33_role_K8", 8)):
        if not os.path.exists(f"results/{run}/res.json"): continue
        X = data(run, K); y = np.array([g for *_, g in X]); p = norm_pred(X, a, al, K)
        r2 = 1 - ((p - y) ** 2).sum() / ((y - y.mean()) ** 2).sum(); mae = np.abs(p - y).mean()
        rho = np.corrcoef(np.argsort(np.argsort(p)), np.argsort(np.argsort(y)))[0, 1]
        print(f"{run}: R2 {r2:.3f}  MAE {mae:.3f}  Spearman {rho:+.2f}  (n={len(X)})")
        for (m, *_), pi, yi in sorted(zip(X, p, y), key=lambda t: t[2]): print(f"   {m:22s} measured {yi:6.3f}  predicted {pi:6.3f}")
        out[run] = {"r2": r2, "mae": mae, "spearman": rho}
    print(f"fit on K=8: a = {a:.3f}, alpha (weight of in-degree) = {al:.2f}")
    os.makedirs("results/s37_spectral", exist_ok=True); json.dump(out, open("results/s37_spectral/local_law.json", "w"), indent=1)
