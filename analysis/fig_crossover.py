"""Crossover figure: val bpb vs phase-A steps per worker T (H=600, K=4)."""
import json, os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
runs = {1500: "s1_domain", 3000: "s9_T3000", 6000: "s4_T6000", 12000: "s10_T12000"}
fin = lambda v: v[-1][1] if isinstance(v, list) else v
grow = {1500: "s1_domain", 3000: "s9_T3000", 6000: "s8_grow1_T6000", 12000: "s10_T12000"}
fig, ax = plt.subplots(figsize=(5, 3.4))
for key, src, c, lab, mk in (("heal_cross", runs, "#2874a6", "E2D (K=4 parallel workers)", "o"),
                             ("grow1", grow, "#c0392b", "Grow-from-one (same FLOPs, 4x seq. time)", "s"),
                             ("dense_flop", runs, "#555", "Dense from scratch (same FLOPs)", "^"),
                             ("ens", runs, "#aaa", "Logit ensemble", "v")):
    xs, ys = [], []
    for T, n in src.items():
        f = f"results/{n}/res.json"
        if os.path.exists(f):
            r = json.load(open(f))
            if key in r: xs.append(T); ys.append(fin(r[key]))
    ax.plot(xs, ys, mk + "-", c=c, label=lab)
ax.set_xscale("log", base=2); ax.set_xlabel("phase-A steps per worker $T$"); ax.set_ylabel("val bits/byte")
ax.legend(fontsize=7, frameon=False); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig("paper/figures/fig_cross.pdf"); fig.savefig("docs/assets/fig_cross.png", dpi=160); print("ok")
