# Autoresearch: E2D-1.2B (Ensemble-to-Dense on LFM2-1.2B)

## Objective
Develop E2D into its own model, E2D-1.2B, built on `LiquidAI/LFM2-1.2B`: branches trained separately (LoRA task
branches) are composed into ONE dense model of the base's size. Every kept change must be a method that can be
described in the paper (a merge rule, a composition step, a training step), not a hyper-parameter tweak.

## Metrics
- **Primary**: `score` (mean accuracy over seeds of the light benchmark, higher is better). See `.auto/benchmark.md`.
- **Secondary**: `std` (seed std), `time_s` (Kaggle kernel wall time).

## How to Run
`.auto/measure.sh` prints one line `score=... std=... time_s=...` once the Kaggle CPU kernel for the current
`e2d/e2d12b/` code has finished; before that it pushes/polls and exits 3 (PENDING). Results are cached in
`.auto/results/<hash>.json` (hash of `e2d/e2d12b/*.py`). For the runtime: `bash .auto/measure.sh | tr ' ' '\n' | sed 's/^/METRIC /'`.

## Files in Scope
- `e2d/e2d12b/pipeline.py`: `merge()` and `build()`, the E2D-1.2B composition method (what rounds change).
- `e2d/e2d12b/*.py`: new method modules (e.g. distillation).
- `.auto/*.md`: session notes.

## Off Limits
- `e2d/e2d12b/light_eval.py` and `.auto/benchmark.md` (the benchmark is frozen).
- Any other branch (read only). No Hugging Face uploads. No tokens in code or logs.
- This machine runs no training or evaluation; everything runs on Kaggle.
- GPU policy (relaxed by the user, Dec 15): branch training for the benchmark runs on a Kaggle GPU kernel. A GPU job
  for a kept idea may be submitted without asking when its light gain is >= 1 x std over baseline 2 or the estimated
  chance of a full-scale gain is >= 0.5; every job is logged in `.auto/gpu_queue.md` (command, reason, expectation,
  GPU hours). Cap: 12 GPU hours per week for this session. Light evaluation stays on Kaggle CPU.

## Constraints
- At most 10 rounds, then stop and report.
- Keep only if score - baseline2 > 2 x max(std_candidate, std_baseline2); discarded ideas are logged with the reason.
- Branch: `autoresearch/e2d-1.2b` (from main).

## What's Been Tried
(updated after each round)
