# GPU queue and log (relaxed policy: see .auto/prompt.md; cap 12 GPU h / week)

Format: order, command, why, expected outcome. Commands assume a Kaggle 2xT4 kernel cloned at branch
autoresearch/e2d-1.2b.

## Submitted
| When | Kernel | Command | Why | GPU h (est.) |
|---|---|---|---|---|
| 2026-12-15 | e2d12b-x | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 150 --bs 4 --lora 16 --save_adapter | branches for the benchmark (CPU queue full) | ~0.5 |

## Queued (not submitted)
| Order | Idea | Command (Kaggle 2xT4) | Why | Expectation | GPU h |
|---|---|---|---|---|---|
| 3 (low) | R7 ensemble-to-dense distillation at real budget | candidate 07 with DISTILL_STEPS=600, DISTILL_BS=8 on cuda (teachers in fp16) | 40 CPU steps barely moved the student (light result 0.7244, within noise of B2) | +0-2 points if distillation can recover averaging loss; low confidence (~0.3) | ~1.5 |
