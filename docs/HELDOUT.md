# Held-out evaluation of E2D-1.2B (tasks no branch was trained on)

Zero-shot log-likelihood multiple choice, 500 items per task (items 0-499), Kaggle CPU, scripts/gpu/evaluate.py.
- Clean held-out: CommonsenseQA (validation), Social IQa (validation, lighteval/siqa mirror), QASC (validation),
  PIQA (validation, baber/piqa mirror). None of these is in any branch's training data.
- RACE* (test) is only near-held-out: RACE train is part of MMLU auxiliary_train, which the knowledge branch used.
- acc = argmax of the summed continuation log-likelihood; acc_norm = per-byte normalised. A single-task difference
  under about 4 points is within noise at 500 items; the 4-task mean is tighter (about +-2).

**acc**

| Model | RACE* | CSQA | SIQA | QASC | PIQA | Mean (4 clean) | Mean (5) |
|---|---|---|---|---|---|---|---|
| LFM2-1.2B (base) | 44.4 | 55.4 | 46.2 | 51.6 | 74.0 | 56.8 | 54.3 |
| E2D: KnOTS-TIES (no distillation) | 52.2 | 59.4 | 50.4 | 59.6 | 76.2 | 61.4 | 59.6 |
| **E2D-1.2B: KnOTS-TIES + Depth-MOPD** | 53.0 | 61.2 | 49.4 | 60.2 | 75.6 | 61.6 | 59.9 |
| Control: multi-task LoRA r64 | 50.8 | 62.0 | 51.4 | 59.0 | 74.8 | 61.8 | 59.6 |

**acc_norm**

| Model | RACE* | CSQA | SIQA | QASC | PIQA | Mean (4 clean) | Mean (5) |
|---|---|---|---|---|---|---|---|
| LFM2-1.2B (base) | 47.6 | 54.0 | 53.4 | 54.6 | 77.0 | 59.8 | 57.3 |
| E2D: KnOTS-TIES (no distillation) | 54.2 | 63.2 | 63.0 | 64.8 | 76.0 | 66.8 | 64.2 |
| **E2D-1.2B: KnOTS-TIES + Depth-MOPD** | 56.8 | 61.2 | 61.4 | 64.4 | 76.0 | 65.8 | 64.0 |
| Control: multi-task LoRA r64 | 55.0 | 60.8 | 62.6 | 67.0 | 75.2 | 66.4 | 64.1 |

## Findings
1. **Task fine-tuning transfers to unseen tasks.** E2D-1.2B beats its own base (LFM2-1.2B) on the four clean
   held-out tasks by +4.8 (acc) and +6.0 (acc_norm) mean points: CSQA +5.8 / +7.2, QASC +8.6 / +9.8, SIQA +3.2 / +8.0.
   PIQA (physical commonsense, nothing similar in the branches' data) is flat (+1.6 / -1.0).
2. **Distillation is neutral on unseen tasks.** E2D-1.2B vs KnOTS-TIES alone: +0.2 (acc), -1.0 (acc_norm) on the
   4-task mean; Depth-MOPD's in-distribution gain does not cost generalisation, but it does not add any either.
3. **E2D ties joint training out of distribution too.** E2D-1.2B vs the multi-task LoRA r64 control: -0.2 (acc),
   -0.6 (acc_norm), within noise. As in distribution, E2D's case is modularity, not accuracy at equal compute.

Frontier rows (Qwen2.5-1.5B, LFM2.5-1.2B-Base, Qwen3.5-0.8B-Base, OLMo-2-0425-1B) are running and will be added here.
