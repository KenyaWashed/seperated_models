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

extra = []
for name, label in (("s3_long", "long healing $H{=}2400$"), ("s3_iid", "iid shards"), ("s3_seed1", "seed 1")):
    r = R.get(name)
    if not r: continue
    for k in ("ens", "heal_diag", "heal_full", "heal_cross", "dense_flop"):
        if k in r: extra.append(f"{label} & {k.replace('_', '-')} & {fin(r[k]):.3f} \\\\\n")
if extra:
    out.append(r"""\begin{table}[t]\centering\small
\caption{Stage 3: longer healing, iid vs.\ domain shards, and seed replication.}\label{tab:s3}
\begin{tabular}{llc}\toprule Setting & Method & bpb \\\midrule
%s\bottomrule\end{tabular}\end{table}
""" % "".join(extra))
open("paper/results_tables.tex", "w").write("\n".join(out))
print("\n".join(out))
