# GPU queue and log (relaxed policy: see .auto/prompt.md; cap 12 GPU h / week)

Format: order, command, why, expected outcome. Commands assume a Kaggle 2xT4 kernel cloned at branch
autoresearch/e2d-1.2b.

## Submitted
| When | Kernel | Command | Why | GPU h (est.) |
|---|---|---|---|---|
| 2026-12-15 | e2d12b-x | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 150 --bs 4 --lora 16 --save_adapter | branches for the benchmark (CPU queue full) | ~0.5 |
| 2026-12-18 | e2d12b-xfull | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 1500 --bs 8 --lora 64 --save_adapter (2xT4) | GPU queue #1, approved by the user on Dec 18 | ~2-3 |
| 2026-12-18 | e2d12b-x-lori | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 150 --bs 4 --lora 16 --lori --save_adapter | round 12 (LoRI-D branches, report step 3); light branches like baseline 2 | ~0.5 |
| 2026-12-18 | e2d12b-xfull (result) | | reading and common finished 1500 steps (train acc 0.975 / 0.80); knowledge crashed early on a transient sigstore TUF metadata error (the same code trained knowledge in e2d12b-x-lori an hour later) | ~0.85 used |
| 2026-12-19 | e2d12b-xfull-k | same as e2d12b-xfull with --groups knowledge (GPU1 only) | retrain the failed knowledge branch (done: 1500 steps, train acc 0.755, ~1.2 h); then .auto/kernels/e2d12b-f-ta05full with --src e2d12b-xfull,e2d12b-xfull-k | push refused on Dec 18 19:30 UTC (weekly GPU quota); pushed Dec 19 00:45 UTC after the reset | ~0.9 |

## Queued (not submitted; nothing passed the keep rule, so nothing qualifies for auto-submission)
Run order:
| Order | Idea | Command (Kaggle 2xT4, branch autoresearch/e2d-1.2b) | Why | Expectation | GPU h |
|---|---|---|---|---|---|
| 1 | Full-budget E2D-1.2B baseline | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 1500 --bs 8 --lora 64 --save_adapter; then the HRM-suite eval (scripts/gpu/evaluate.py, ARC-C/ARC-E/WG/BoolQ/MMLU/HS, items 0-499 and 500-999) of task arithmetic lam 0.5 | the light branches (150 steps) are weak; every merge rule landed within noise of TA. Real numbers for the model card and a fair stage for merge rules | reproduces the LFM2.5 result pattern (large ARC/WG/HS gains over the base) on LFM2-1.2B | ~4 |
| 2 (DONE on CPU, Dec 19: 69.63 / 69.83 vs TA 68.60 / 68.20; KEPT as the E2D-1.2B method) | KnOTS-TIES at full budget | merge the order-1 adapters with .auto/candidates/09_knots.py and run the same eval | best light score (0.7356 +- 0.0102 vs 0.7300 +- 0.0145) and lowest seed std, but within noise | 0 to +1 point; confidence ~0.35 | ~1 (eval only) |
| 3 | Ensemble distillation at real budget | .auto/candidates/07_distill.py with DISTILL_STEPS=600, DISTILL_BS=8 on cuda (teachers fp16), after order 1 | 40 CPU steps barely moved the student | 0 to +2 points; confidence ~0.3 | ~1.5 |
