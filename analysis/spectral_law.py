"""Stage 37: which GRAPH property of the wiring predicts healing quality? (uses only stored results)
For every whole-network wiring of the same frozen experts, normalised gap g = (bpb - bpb_all) / (bpb_none - bpb_all),
and graph features of the directed adjacency A (A[i][j] = 1: expert i reads expert j):
  m (edges), mean degree, min in-degree, min out-degree, lambda2 of the symmetrised Laplacian (algebraic connectivity),
  lambda2 of the directed in-Laplacian (real part), and the 'expected loss of a reader-weighted info flow'.
Reports Spearman rho of each feature against g, and the best 1-feature log-linear fit."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from e2d.merge import topology  # noqa: E402

fin = lambda v: v[-1][1] if isinstance(v, list) else v


def feats(A):
    A = np.array(A, float); K = len(A); S = ((A + A.T) > 0).astype(float)
    Ls = np.diag(S.sum(1)) - S; lam_s = np.sort(np.linalg.eigvalsh(Ls))[1]
    Ld = np.diag(A.sum(1)) - A; ev = np.sort(np.linalg.eigvals(Ld).real); lam_d = ev[1]
    P = (A + np.eye(K)) / (A + np.eye(K)).sum(1, keepdims=True)  # one connector hop: reader averages self + sources
    sv = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]; slem = sv[1] if K > 1 else 0.0  # mixing rate (2nd |eigenvalue|)
    return {"edges": A.sum(), "min_in": A.sum(1).min(), "min_out": A.sum(0).min(), "deg_var": A.sum(1).var() + A.sum(0).var(),
            "lambda2_sym": lam_s, "lambda2_dir": lam_d, "mix_gap": 1 - slem}


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); return np.corrcoef(rx, ry)[0, 1]


def adj_of(r, m, K):
    if m + "_adj" in r:
        a = r[m + "_adj"]; return a[0] if isinstance(a[0][0], list) else a
    name = m.replace("topo_", "")
    return topology(name, K)


if __name__ == "__main__":
    out = {}
    for run, K in (("s4_K8", 8), ("s4_T6000", 4), ("s33_role_K8", 8)):
        if not os.path.exists(f"results/{run}/res.json"): continue
        r = json.load(open(f"results/{run}/res.json")); b0, b1 = fin(r["topo_none"]), fin(r["topo_all"])
        ms = [m for m in r if m.startswith("topo_") and "@L" not in m and "learnL" not in m and not any(m.endswith(s) for s in ("_adj", "_score", "_dense", "_params", "_edges", "_trainable", "_connector_params"))]
        rows = []
        for m in ms:
            if m in ("topo_none", "topo_all"): continue
            g = (fin(r[m]) - b1) / (b0 - b1); rows.append((m, g, feats(adj_of(r, m, K))))
        print(f"\n== {run} (K={K}, n={len(rows)} wirings; none {b0:.3f}, all {b1:.3f})")
        for m, g, f in sorted(rows, key=lambda t: t[1]):
            print(f"  {m:22s} gap {g:6.3f}  " + " ".join(f"{k}={v:.2f}" for k, v in f.items()))
        gs = np.array([g for _, g, _ in rows]); res = {}
        for k in rows[0][2]:
            x = np.array([f[k] for _, _, f in rows]); res[k] = spearman(x, gs)
        print("  Spearman rho vs gap: " + "  ".join(f"{k} {v:+.2f}" for k, v in res.items()))
        out[run] = {"spearman": res, "rows": [(m, g, {k: float(v) for k, v in f.items()}) for m, g, f in rows]}
    os.makedirs("results/s37_spectral", exist_ok=True); json.dump(out, open("results/s37_spectral/res.json", "w"), indent=1)
