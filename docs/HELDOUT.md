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


## Frontier reference models (Dec 22; strongest open model per size class, 1.7-5B; 7-27B after the GPU reset)

Same protocol for every row (visible split, items 0-499; held-out tasks as above). The six main tasks use acc_norm for
ARC-C and HellaSwag (the docs/COMPARISON.md convention); E2D-1.2B was fine-tuned on those tasks' training splits, the
reference models were not. The four held-out tasks (CSQA, SIQA, QASC, PIQA) are unseen by every model in the table.

| Model | Params (B) | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean (6 trained-on tasks) | CSQA | SIQA | QASC | PIQA | Held-out mean acc | Held-out mean acc_norm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **E2D-1.2B (ours)** | 1.17 | 70.6 | 88.0 | 67.8 | 84.4 | 57.6 | 50.6 | 69.8 | 61.2 | 49.4 | 60.2 | 75.6 | 61.6 | 65.8 |
| LFM2-1.2B (E2D's base) | 1.17 | 53.0 | 78.8 | 58.4 | 64.4 | 57.2 | 49.6 | 60.2 | 55.4 | 46.2 | 51.6 | 74.0 | 56.8 | 59.8 |
| Multi-task LoRA r64 (control) | 1.17 | 70.0 | 88.2 | 70.2 | 84.6 | 55.6 | 51.2 | 70.0 | 62.0 | 51.4 | 59.0 | 74.8 | 61.8 | 66.4 |
| Qwen/Qwen3-1.7B-Base | 1.72 | 44.6 | 71.0 | 62.4 | 78.8 | 66.0 | 59.0 | 63.6 | 56.2 | 44.2 | 41.2 | 75.4 | 54.2 | 56.2 |
| Qwen/Qwen3.5-2B-Base | 2.27 | 45.8 | 75.4 | 64.8 | 70.8 | 62.4 | 59.8 | 63.2 | 44.2 | 40.4 | 44.4 | 75.8 | 51.2 | 53.3 |
| HuggingFaceTB/SmolLM3-3B-Base | 3.08 | 50.6 | 77.8 | 69.2 | 79.4 | 59.6 | 67.2 | 67.3 | 55.8 | 45.0 | 50.2 | 79.6 | 57.7 | 59.8 |
| microsoft/Phi-4-mini-instruct | 3.84 | 59.2 | 81.0 | 72.8 | 80.8 | 69.2 | 62.8 | 71.0 | 65.8 | 51.4 | 59.4 | 77.8 | 63.6 | 66.0 |
| Qwen/Qwen3.5-4B-Base | 4.66 | 53.8 | 81.0 | 72.0 | 85.0 | 77.0 | 67.2 | 72.7 | 54.6 | 47.6 | 45.6 | 81.0 | 57.2 | 58.4 |
| google/gemma-4-E2B | 5.1 | 50.4 | 78.2 | 67.2 | 79.0 | 55.8 | 64.2 | 65.8 | 58.6 | 43.2 | 62.6 | 79.0 | 60.9 | 63.8 |

Where E2D-1.2B stands:
- **Held-out tasks (the fair comparison):** E2D-1.2B (61.6 acc / 65.8 acc_norm) beats Qwen3-1.7B-Base, Qwen3.5-2B-Base,
  SmolLM3-3B-Base, Qwen3.5-4B-Base (+4.4 / +7.4, a model 4x larger) and gemma-4-E2B, and ties Phi-4-mini-instruct
  (3.84B; 63.6 / 66.0, within noise). Per task it is best on CSQA among the base models; PIQA (physical commonsense) is
  its weakest point (75.6; the 3-5B models reach 77.8-81.0).
- **Six trained-on tasks:** E2D-1.2B (69.8) beats every model up to 3B and gemma-4-E2B, and is below Phi-4-mini (71.0)
  and Qwen3.5-4B-Base (72.7), which lead on MMLU (69.2 / 77.0 vs 57.6) and HellaSwag.
- Caveats: part of the held-out gain may come from familiarity with the zero-shot multiple-choice format rather than
  new knowledge (the instruction-tuned Phi-4-mini, also format-familiar, is the closest competitor); the multi-task
  control matches E2D-1.2B here too; 500 items per task, so differences under ~2 points in a 4-task mean are noise.


Smaller reference models on the same held-out tasks (their six-task rows are in docs/COMPARISON.md):

| Model | Params (B) | CSQA | SIQA | QASC | PIQA | Held-out mean acc | Held-out mean acc_norm |
|---|---|---|---|---|---|---|---|
| LFM2.5-1.2B-Base | 1.17 | 56.8 | 44.0 | 55.8 | 74.8 | 57.9 | 59.8 |
| Qwen3.5-0.8B-Base | 0.75 | 41.6 | 38.8 | 36.6 | 71.0 | 47.0 | 50.4 |
| Qwen2.5-1.5B | 1.54 | 55.8 | 46.4 | 41.4 | 77.0 | 55.2 | 55.7 |
| OLMo-2-0425-1B | 1.48 | 55.2 | 41.8 | 51.6 | 76.2 | 56.2 | 60.0 |

E2D-1.2B (61.6 / 65.8) is above all four.
