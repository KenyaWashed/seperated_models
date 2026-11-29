"""Fig: val bpb vs total training FLOPs (in units of one dense/merged step) for long regime."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
r = json.load(open("results/s3_long/res.json")); r2 = json.load(open("results/s1_domain/res.json"))
K, T = 4, 1500; A = K * T / K**2  # phase-A FLOPs in big-step units (=375)
fig, ax = plt.subplots(figsize=(5, 3.4))
s, v = zip(*r2["dense_long@x5"]); ax.plot(s, v, "o-", c="#555", label="Dense (from scratch)")
s, v = zip(*r["dense_flop"]); ax.plot(s, v, "s--", c="#999", label="Dense, equal-FLOP run")
for k, c, lab in (("heal_full", "#c0392b", "E2D full heal"), ("heal_cross", "#2874a6", "E2D cross-only heal")):
    s, v = zip(*r[k]); ax.plot([A] + [A + x for x in s], [r["heal_full_init"] if "heal_full_init" in r else r2["ens"]] + list(v), "o-", c=c, label=lab)
ax.axvline(A, c="#bbb", lw=0.8, ls=":"); ax.text(A + 30, 2.5, "merge\n(=ensemble)", fontsize=7, color="#777")
ax.set_xlabel("total training FLOPs (dense-step units)"); ax.set_ylabel("val bits/byte"); ax.legend(fontsize=7, frameon=False)
ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig("paper/figures/fig_long.pdf"); fig.savefig("docs/assets/fig_long.png", dpi=160); print("ok")
