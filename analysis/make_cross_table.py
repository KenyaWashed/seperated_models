import json, os
fin = lambda v: v[-1][1] if isinstance(v, list) else v
rows = []
for T, n, g in ((1500, "s1_domain", "s1_domain"), (3000, "s9_T3000", "s9_T3000"), (6000, "s4_T6000", "s8_grow1_T6000"), (12000, "s10_T12000", "s10_T12000")):
    if not os.path.exists(f"results/{n}/res.json"): continue
    r = json.load(open(f"results/{n}/res.json")); q = json.load(open(f"results/{g}/res.json")) if os.path.exists(f"results/{g}/res.json") else {}
    if "heal_cross" not in r: continue
    f = lambda d, k: f"{fin(d[k]):.3f}" if k in d else "--"
    rows.append(f"{T} & {sum(r['small_each'])/4:.3f} & {f(q,'single_long')} & {f(r,'ens')} & {f(r,'heal_cross')} & {f(q,'grow1')} & {f(r,'dense_flop')} \\\\\n")
open("paper/tables/cross_table.tex", "w").write(r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{4pt}
\caption{Crossover numbers (val bpb). ``Single $KT$'' is one small model trained $K T$ steps on all data (the starting point of grow-from-one).}\label{tab:crossnum}
\begin{tabular}{rcccccc}\toprule $T$ & small ($T$) & single ($KT$) & ensemble & \E{}-cross & grow-from-one & dense-FLOP\\\midrule
""" + "".join(rows) + r"""\bottomrule\end{tabular}\end{table}
""")
print("".join(rows))
