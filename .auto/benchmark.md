# E2D-1.2B fixed light benchmark (frozen for the whole session; do not edit)

Command: `.auto/measure.sh` (candidate = current `e2d/e2d12b/` code) or `.auto/measure.sh base` (baseline 1).
Output, exactly one line: `score=<mean over seeds> std=<std over seeds> time_s=<kernel wall time>`.
Evaluation runs on a Kaggle CPU kernel (4 cores, fp32); branches are trained once on a Kaggle GPU kernel. This
machine only builds kernels and reads results.

## Tasks (zero-shot log-likelihood ranking, templates of scripts/gpu/evaluate.py)
| Task | Pool | Notes |
|---|---|---|
| BoolQ | google/boolq validation, items 2000-3269 | outside every split used in docs/RESEARCH_LOG.md |
| ARC-Easy | allenai/ai2_arc ARC-Easy **validation** split | the log evaluates ARC on test |
| WinoGrande | winogrande_xl validation, items 1000-1266 | partial scoring |

## Seeds
Seed s in {0, 1, 2} draws 100 items per task with `random.Random(s).sample` (same items for every candidate).
Seed score = mean accuracy over the three tasks. Reported score = mean over seeds; std = sample std over seeds.
A seed here is an item sample, so std measures item-sampling noise; branch training is fixed (seed 0).

## Baselines
- Baseline 1: `LiquidAI/LFM2-1.2B` as released (`measure.sh base`).
- Baseline 2: the E2D pipeline of the research log on LFM2-1.2B: three LoRA branches (rank 16, 150 steps x batch 4,
  trained once on a Kaggle T4 with fp16 autocast, groups reading / knowledge / common of `e2d/task_data.py`), merged by task arithmetic, lambda 0.5
  (`e2d/e2d12b/pipeline.py` at the session's first commit).

## Keep rule
Keep a change only if score - baseline2 > 2 x max(std_candidate, std_baseline2). Otherwise discard and log why.

## Light vs full
Light branches (150 steps) are far shorter than the 1,500-step experts in the log, so absolute numbers are lower;
the benchmark ranks merge methods. Full-scale runs of kept ideas go to `.auto/gpu_queue.md`.
