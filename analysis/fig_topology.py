"""Topology study: val bpb vs trainable connector parameters for each wiring of the same frozen experts."""
import json, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fin = lambda v: v[-1][1] if isinstance(v, list) else v
RUNS = [("s4_K8", "$K{=}8$ ($d{=}32$, $T{=}1.5$k)"), ("s3_seed1", "$K{=}4$ ($d{=}64$, $T{=}1.5$k, seed 1)"), ("s4_T6000", "$K{=}4$ ($d{=}64$, $T{=}6$k)")]
NAMES = {"topo_none": "none (norms+head only)", "topo_chain": "chain $i\\leftarrow i{-}1$", "topo_star": "star",
         "topo_ring": "ring", "topo_rand": "random (\\#edges = ring)", "topo_rand1": "random, graph 2", "topo_rand2": "random, graph 3", "topo_hypercube": "hypercube (3-regular)", "topo_cycle": "directed cycle (1-regular)",
         "topo_circ2": "circulant $\\pm1,\\pm2$ (4-regular)", "topo_circ3": "circulant $\\pm1..\\pm3$ (6-regular)",
         "topo_reg1": "random 2-regular (1)", "topo_reg2": "random 2-regular (2)", "topo_reg3": "random 2-regular (3)", "topo_reg4": "random 2-regular (4)",
         "topo_all": "all-to-all", "topo_all@L0-2": "all-to-all, layers 1--2 only", "topo_all@L2-4": "all-to-all, layers 3--4 only",
         "topo_ring@L0-2": "ring, layers 1--2 only", "topo_ring@L2-4": "ring, layers 3--4 only",
         "topo_ringperm1": "ring over permuted experts (1)", "topo_ringperm2": "ring over permuted experts (2)", "topo_ringperm3": "ring over permuted experts (3)",
         "topo_learnL@1e-3": "learned per layer (top-$m$ each)", "topo_learn@1e-3": "learned (top-$m$ edges, $m$ = ring)", "topo_learnR@1e-3": "learned, in-degree 2 each", "topo_learnB@1e-3": "learned, balanced (in = out = 2), max score", "topo_learnA@1e-3": "balanced, MIN score (control)", "route": "token router (BTX-style)", "stack": "serial stack"}
rows, fig, axs = [], *plt.subplots(1, 3, figsize=(12, 3.4))
for ax, (run, lab) in zip(axs, RUNS):
    if not os.path.exists(f"results/{run}/res.json"): continue
    r = json.load(open(f"results/{run}/res.json")); rows.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{lab}}}: ensemble {r['ens']:.3f}, heal-diag {fin(r['heal_diag']) if 'heal_diag' in r else float('nan'):.3f}}} \\\\")
    for m, n in NAMES.items():
        if m not in r: continue
        cp = r.get(m + "_connector_params", r.get(m + "_trainable", 0)); e = r.get(m + "_edges", "--")
        rows.append(f"{n} & {e} & {cp/1e6:.2f}M & {fin(r[m]):.3f} \\\\")
        if m.startswith("topo") and "@L" not in m:
            ax.scatter(cp / 1e6, fin(r[m]), zorder=3); ax.annotate(m.replace("topo_", "").split("@")[0], (cp / 1e6, fin(r[m])), fontsize=7, xytext=(3, 3), textcoords="offset points")
    for k, ls in (("ens", ":"), ("dense_flop", "--")):
        if k in r: ax.axhline(fin(r[k]), ls=ls, c="gray", lw=1); ax.text(ax.get_xlim()[1] if False else 0, fin(r[k]), k, fontsize=7, va="bottom")
    ax.set_title(lab, fontsize=9); ax.set_xlabel("trainable connector params (M)"); ax.set_ylabel("val bpb")
    rows.append("\\midrule")
plt.tight_layout(); os.makedirs("paper/figures", exist_ok=True); plt.savefig("paper/figures/fig_topo.pdf"); plt.savefig("docs/assets/fig_topo.png", dpi=150)
tab = r"""\begin{table}[t]\centering\small
\caption{Connection topology of the same frozen experts (val bpb after $H{=}600$ healing steps; all wirings start from exactly the ensemble function). Edges are directed ($i$ reads $j$).}\label{tab:topo}
\begin{tabular}{lccc}\toprule Wiring & Edges & Trainable conn. & bpb \\\midrule
%s
\bottomrule\end{tabular}\end{table}""" % "\n".join(rows[:-1])
open("paper/tables/topo_table.tex", "w").write(tab); print(tab)

# Degree law (Stage 30): regular wirings of the K=8 experts, remaining gap to all-to-all vs degree
r = json.load(open("results/s4_K8/res.json")); import numpy as np
reg = {0: ["topo_none"], 1: ["topo_cycle"], 2: ["topo_ring", "topo_reg1", "topo_reg2", "topo_reg3", "topo_reg4", "topo_ringperm1", "topo_ringperm2", "topo_ringperm3"],
       3: ["topo_hypercube"], 4: ["topo_circ2"], 6: ["topo_circ3"]}
b0, b7 = fin(r["topo_none"]), fin(r["topo_all"]); ds, gs = [], []
fig, ax = plt.subplots(figsize=(4, 3))
for d, ms in reg.items():
    for m in ms:
        if m in r: g = (fin(r[m]) - b7) / (b0 - b7); ax.scatter(d, max(g, 3e-3), c="C0", s=14, zorder=3); ds.append(d); gs.append(g)
fit = [(d, g) for d, g in zip(ds, gs) if 0 < d < 5]; a_, c_ = np.polyfit([d for d, _ in fit], np.log([g for _, g in fit]), 1)
xx = np.linspace(0, 6.2, 50); ax.plot(xx, np.exp(c_ + a_ * xx), "--", c="gray", lw=1, label=f"fit $d{{\\leq}}4$: gap $\\propto e^{{{a_:.2f}d}}$")
ax.set_yscale("log"); ax.set_xlabel("degree $d$ (connectors read per expert)"); ax.set_ylabel("remaining gap to all-to-all")
ax.set_title("$K{=}8$ regular wirings", fontsize=9); ax.legend(fontsize=8); plt.tight_layout()
plt.savefig("paper/figures/fig_degree.pdf"); plt.savefig("docs/assets/fig_degree.png", dpi=150); print("degree fit slope", a_)
