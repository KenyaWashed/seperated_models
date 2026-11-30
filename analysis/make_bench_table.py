"""Benchmark tables: our models (results/b_*/bench.json) next to PUBLISHED larger models.
Published numbers are copied from the cited papers (test perplexity, word level) and from the official
BLiMP results file (benchmarks/blimp_models_summary.jsonl)."""
import json, os
PUB_PPL = {  # name: (params, PTB test ppl, WT2 test ppl, cite, note)
 "KN-5 n-gram":            ("--",  141.2, None, "mikolov2012context", ""),
 "LSTM (medium)":          ("20M", 82.2,  None, "zaremba2014recurrent", ""),
 "LSTM (large)":           ("66M", 78.4,  None, "zaremba2014recurrent", ""),
 "AWD-LSTM":               ("24M/33M", 57.3, 65.8, "merity2018regularizing", ""),
 "Transformer-XL":         ("24M", 54.5,  None, "dai2019transformerxl", ""),
 "GPT-2 small (zero-shot)": ("117M", 65.85, 29.41, "radford2019gpt2", "$\\dagger$"),
 "GPT-2 XL (zero-shot)":   ("1542M", 35.76, 18.34, "radford2019gpt2", "$\\dagger$"),
}
B = {k: json.load(open(f"results/b_{k}/bench.json")) for k in ("ptb", "wt2") if os.path.exists(f"results/b_{k}/bench.json")}
lab = {"small (avg of K)": "one small model (avg.)", "ensemble": "logit ensemble of $K{=}4$",
       "heal_diag": "heal-diag (no connectors)", "heal_cross": "\\textbf{\\E{} (ours)}", "dense_flop@lr5e-4": "dense, same FLOPs"}
rows = []
for k, l in lab.items():
    r = [B.get(d, {}).get(k) for d in ("ptb", "wt2")]
    if not any(r): continue
    p = next(x for x in r if x)["params"] / 1e6
    f = lambda x, key, fmt: (fmt % x[key]) if x else "--"
    rows.append(f"{l} & {p:.1f}M & {f(r[0],'test_bpb','%.3f')} & {f(r[0],'word_ppl','%.1f')} & {f(r[1],'test_bpb','%.3f')} & {f(r[1],'word_ppl','%.1f')} \\\\")
pub = [f"{n}{note}~\\cite{{{c}}} & {p} & -- & {a if a else '--'} & -- & {b if b else '--'} \\\\" for n, (p, a, b, c, note) in PUB_PPL.items()]
t1 = r"""\begin{table}[t]\centering\small\setlength{\tabcolsep}{3.5pt}
\caption{Standard LM benchmarks (test sets). Our models are byte-level, trained on CPU with $\le$4 workers; perplexities are converted to the word level ($2^{\text{bits}/\#\text{tokens}}$, standard token counts incl.\ \texttt{<eos>}). Published models are word-level, heavily regularised and trained on GPUs; $\dagger$: zero-shot, trained on 40\,GB of WebText.}\label{tab:bench}
\begin{tabular}{lccccc}\toprule
 & & \multicolumn{2}{c}{PTB} & \multicolumn{2}{c}{WikiText-2} \\ Model & Params & bpb & ppl & bpb & ppl \\\midrule
%s\midrule
%s\bottomrule\end{tabular}\end{table}""" % ("\n".join(rows), "\n".join(pub))
# BLiMP
S = {json.loads(l)["UID"]: json.loads(l) for l in open("benchmarks/blimp_models_summary.jsonl")}
br = [f"{lab[k]} (trained on {d.upper()}) & {B[d][k]['params']/1e6:.1f}M & {100*B[d][k]['blimp']:.1f} \\\\" for d in B for k in lab if k in B[d]]
pubb = [("5-gram (3.1B tokens)", "ngram"), ("LSTM (83M tokens)", "lstm"), ("Transformer-XL (103M tokens)", "txl"), ("GPT-2 (WebText, 40GB)", "gpt2")]
br2 = [f"{n}~\\cite{{warstadt2020blimp}} & -- & {100*S['overall'][k]:.1f} \\\\" for n, k in pubb]
t2 = r"""\begin{table}[t]\centering\small
\caption{Zero-shot BLiMP accuracy (\%%, 67 paradigms $\times$ 1000 minimal pairs; chance 50). Published rows from the official BLiMP results. Our models saw only 1--2M words of training text.}\label{tab:blimp}
\begin{tabular}{lcc}\toprule Model & Params & BLiMP \\\midrule
%s\midrule
%s\bottomrule\end{tabular}\end{table}""" % ("\n".join(br), "\n".join(br2))
open("paper/tables/bench_tables.tex", "w").write(t1 + "\n\n" + t2 + "\n")
print(t1); print(t2)
