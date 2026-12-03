"""Inference cost of each composition (per token, multiply-accumulates of the projection matmuls; attention-score and
embedding/head costs are the same for every wiring and reported separately). Toy setting: K experts of width d, L layers,
qkv (3d x d), o (d x d), fc (4d x d), pr (d x 4d) per expert -> 12 d^2 MACs per expert-layer.
  block-diagonal experts (ensemble / "none"): K * 12 d^2 L
  sparse graph with E directed edges, block-sparse kernels: (K + E) * 12 d^2 L
  all-to-all (dense merged model): K^2 * 12 d^2 L
  bus of rank r: K * 12 d^2 L + per linear K r (d_in + chunks * d_out)  (A: K r d_in, B: K d_out r, summed over linears)
Writes results/inference_cost.json and a markdown table, pairing each with its measured val bpb (Kaggle runs)."""
import json, os

def costs(K, d=32, L=4, r=None, E=None):
    base = 12 * d * d * L
    if r is not None:
        lin = [(d, 3 * d), (d, d), (d, 4 * d), (4 * d, d)]  # (d_in, d_out) of qkv, o, fc, pr per expert
        return K * base + L * sum(K * r * (di + do) for di, do in lin)
    if E is not None: return (K + E) * base
    return None

rows = []
for K, meas in ((8, {"none": 2.4535, "ring": 2.1565, "circ2": 2.0728, "all": 2.0261, "bus@64": 2.0559, "abus@64": 2.0042}),
                (32, {"none": 2.2553, "ring": 1.9799, "circ2": 1.9462, "all": 2.0010, "bus@64": 1.9294, "sbus@128": 1.8875, "sbus@256": 1.8554})):
    edges = {"none": 0, "ring": 2 * K, "circ2": 4 * K, "all": K * (K - 1)}
    for name, bpb in meas.items():
        if name in edges: c = costs(K, E=edges[name])
        else:
            r_ = int(name.split("@")[1]); c = costs(K, r=r_)
            if name.startswith("abus"): c += 4 * sum(2 * K * r_ * di for di in (32, 32, 32, 128))  # query/key projections
        rows.append({"K": K, "wiring": name, "proj_MACs_per_token": c, "vs_all": c / costs(K, E=K * (K - 1)), "val_bpb": bpb})
os.makedirs("results", exist_ok=True); json.dump(rows, open("results/inference_cost.json", "w"), indent=1)
print("| K | wiring | projection MACs/token | vs all-to-all | val bpb |\n|---|---|---|---|---|")
for r in rows: print(f"| {r['K']} | {r['wiring']} | {r['proj_MACs_per_token']/1e6:.2f}M | {r['vs_all']*100:.1f}% | {r['val_bpb']:.3f} |")
