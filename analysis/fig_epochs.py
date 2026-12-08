"""Composition vs joint MoE as the corpus shrinks (d=32, K=8, equal FLOPs). Joint run = 25600 x 32 x 128 bytes."""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, shutil
mb = [10.45, 5.50, 3.32, 1.82]; ep = [25600 * 32 * 128 / (m * 1e6) for m in mb]
moe = [1.762, 1.826, 1.916, 2.132]; btx = [1.816, 1.869, 1.912, 2.095]
fig, ax = plt.subplots(figsize=(4.2, 2.8))
ax.plot(ep, [b - m for b, m in zip(btx, moe)], "o-", color="#1f6fb4", label="final checkpoints")
moe_b = [1.762, 1.824, 1.916, 2.073]; btx_b = [1.816, 1.869, 1.912, 2.085]
ax.plot(ep, [b - m for b, m in zip(btx_b, moe_b)], "s--", color="#d9822b", label="best checkpoints (early stopping)"); ax.legend(fontsize=7, loc="lower left")
ax.axhline(0, color="0.5", lw=0.8); ax.set_xscale("log"); ax.set_xticks([10, 20, 30, 60]); ax.set_xticklabels(["10", "20", "30", "60"])
ax.set_xlabel("epochs of the joint run (corpus repetition)"); ax.set_ylabel("BTX $-$ joint MoE (bpb)")
for e, b, m, s in zip(ep, btx, moe, mb): ax.annotate(f"{s:.1f} MB", (e, b - m), textcoords="offset points", xytext=(4, 4), fontsize=7)
ax.text(11, 0.045, "joint better", fontsize=7, color="0.4")
fig.tight_layout(); fig.savefig("paper/figures/fig_epochs.pdf")
for d in ["paper_explained/figures"]: shutil.copy("paper/figures/fig_epochs.pdf", d)
print([round(e, 1) for e in ep], [round(b - m, 3) for b, m in zip(btx, moe)])
