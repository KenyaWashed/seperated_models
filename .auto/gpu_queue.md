# GPU queue and log (relaxed policy: see .auto/prompt.md; cap 12 GPU h / week)

Format: order, command, why, expected outcome. Commands assume a Kaggle 2xT4 kernel cloned at branch
autoresearch/e2d-1.2b.

## Submitted
| When | Kernel | Command | Why | GPU h (est.) |
|---|---|---|---|---|
| 2026-12-15 | e2d12b-x | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 150 --bs 4 --lora 16 --save_adapter | branches for the benchmark (CPU queue full) | ~0.5 |

## Queued (not submitted)
(filled as ideas pass the light benchmark)
