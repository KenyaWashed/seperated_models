"""Generate paper/results_tables.tex from results/*/res.json (numbers are never hand-copied)."""
import json, os, glob
R = {os.path.basename(os.path.dirname(f)): json.load(open(f)) for f in glob.glob("results/*/res.json")}
fin = lambda v: v[-1][1] if isinstance(v, list) else v
def row(name, r, key, note=""):
    if key not in r: return ""
    return f"{name} & {note} & {fin(r[key]):.3f} \\\\\n"

out = []
r = R.get("s1_domain")
if r:
    import statistics
    rows = "".join([
        f"Small model (mean of $K$) & $T$ small steps & {statistics.mean(r['small_each']):.3f} \\\\\n",
        row("Logit ensemble", r, "ens", "phase A only"),
        row("Probability ensemble", r, "ens_prob", "phase A only"),
        row("Dense (width $Kd$), $H$ steps", r, "dense_H", "equal phase-B time"),
        row("Dense-G (grouped arch.), $H$ steps", r, "dense_G", "arch. control"),
        row("Dense, equal total FLOPs", r, "dense_flop", "lr $3\\!\\times\\!10^{-3}$"),
        row("Dense, equal total FLOPs", r, "dense_flop@lr1e-3", "lr $10^{-3}$"),
        row("Dense, equal total FLOPs", r, "dense_flop@lr6e-3", "lr $6\\!\\times\\!10^{-3}$"),
        row("Dense, $5H$ steps", r, "dense_long@x5", "$\\approx3\\times$ E2D FLOPs"),
        "\\midrule\n",
        row("\\E{} heal-diag (no cross links)", r, "heal_diag", "control"),
        row("\\E{} low-rank connectors $r{=}8$", r, "heal_lr8", f"{r.get('heal_lr8_trainable',0)/1e6:.2f}M trainable"),
        row("\\E{} low-rank connectors $r{=}32$", r, "heal_lr32", f"{r.get('heal_lr32_trainable',0)/1e6:.2f}M trainable"),
        row("\\E{} full healing", r, "heal_full", "all params"),
        row("\\E{} cross-only healing", r, "heal_cross", "experts frozen"),
    ])
    out.append(r"""\begin{table}[t]\centering\small
\caption{Stage 1--2 (domain shards, $K{=}4$, $d{=}64$, $L{=}4$, $T{=}1500$, $H{=}600$). Validation bits/byte (lower is better). Small: %.2fM params; merged/dense: %.2fM params.}\label{tab:main}
\begin{tabular}{llc}\toprule Method & Budget / note & bpb \\\midrule
%s\bottomrule\end{tabular}\end{table}
""" % (r["params_small"] / 1e6, r.get("params_big", 0) / 1e6, rows))

SET = [("s1_domain", "$K{=}4$, $T{=}1.5$k, $H{=}600$, domain", 4, 1500, 600),
       ("s3_seed1", "same, seed 1", 4, 1500, 600),
       ("s3_iid", "same, iid shards", 4, 1500, 600),
       ("s4_K8", "$K{=}8$ ($d{=}32$), $H{=}600$", 8, 1500, 600),
       ("s9_T3000", "$K{=}4$, $T{=}3$k, $H{=}600$", 4, 3000, 600),
       ("s4_T6000", "$K{=}4$, $T{=}6$k, $H{=}600$", 4, 6000, 600),
       ("s10_T12000", "$K{=}4$, $T{=}12$k, $H{=}600$", 4, 12000, 600),
       ("s14_tex_T6000", "TeX corpus, $K{=}4$, $T{=}6$k, $H{=}600$", 4, 6000, 600),
       ("s15_K2", "$K{=}2$ ($d{=}128$), $H{=}600$", 2, 1500, 600),
       ("s16_d128", "scale-up: $K{=}4$, $d{=}128$ (width 512), $T{=}3$k", 4, 3000, 600),
       ("s20_d128_T12k", "scale-up: width 512, $T{=}12$k", 4, 12000, 600),
       ("s3_long", "$K{=}4$, $T{=}1.5$k, $H{=}2.4$k", 4, 1500, 2400),
       ("s6_T6000_long", "$K{=}4$, $T{=}6$k, $H{=}2.4$k", 4, 6000, 2400)]
g = lambda r, k: f"{fin(r[k]):.3f}" if k in r else "--"
rows = []
for name, lab, K, T, H in SET:
    r = R.get(name)
    if not r: continue
    par_ = {"s3_long": "s1_domain", "s6_T6000_long": "s4_T6000"}.get(name)
    if par_ and par_ in R: r = {"ens": R[par_]["ens"], **r}
    flop = H + K * T / K**2; par = K * T / K**2 / flop * 100
    dk = [k for k in r if k.startswith("dense_flop") and not k.endswith("_init")]
    if dk: r = {**r, "dense_flop": min((r[k] for k in dk), key=fin)}  # best LR among dense-FLOP variants
    vals = [g(r, k) for k in ("ens", "heal_diag", "heal_cross", "heal_full", "dense_flop")]
    # bold the best
    nums = [float(v) if v != "--" else 9 for v in vals]; b = nums.index(min(nums))
    vals[b] = "\\textbf{" + vals[b] + "}"
    rows.append(f"{lab} & {flop:.0f} ({par:.0f}\\%) & " + " & ".join(vals) + " \\\\\n")
out.append(r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Summary over settings (val bpb). FLOPs in units of one merged/dense step; in parentheses, the share spent in the parallel, communication-free phase A. Dense-FLOP is a dense model of the merged size trained from scratch with the same total FLOPs (best of the learning rates we tried).}\label{tab:s3}
\begin{tabular}{lcccccc}\toprule Setting & FLOPs (par.) & Ensemble & Heal-diag & \E{}-cross & \E{}-full & Dense-FLOP \\\midrule
%s\bottomrule\end{tabular}\end{table}
""" % "".join(rows))
open("paper/tables/results_tables.tex", "w").write("\n".join(out))
print("\n".join(out))
