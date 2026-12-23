---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM2-1.2B
library_name: transformers
pipeline_tag: text-generation
language: [en]
tags: [e2d, ensemble-to-dense, model-merging, knots, ties, distillation, lora, lfm2]
---

# E2D-1.2B

**E2D-1.2B is one dense model built from LiquidAI/LFM2-1.2B with E2D (Ensemble-to-Dense): task branches are trained
separately as LoRA adapters and composed into a single model of the base's size.** This repository holds the model
card. The weights are not uploaded yet; the GitHub repository has the code that builds them.

**At a glance** (details below; all numbers zero-shot log-likelihood unless marked):

| | LFM2-1.2B (base) | **E2D-1.2B** |
|---|---|---|
| Six trained-on tasks (ARC-C, ARC-E, WG, BoolQ, MMLU, HS), mean acc, visible / hidden | 58.20 / 57.90 | **71.87 / 70.93** |
| Four unseen tasks (CSQA, SIQA, QASC, PIQA), mean acc / acc_norm | 56.8 / 59.8 | **61.6 / 65.8** |
| IFEval prompt strict (generation) / GSM8K (generation, CoT) | 57.9 / 65.8 | 59.1 / 65.5 |
| ProofWriter depth 3 (3-way) | 39.0 | **64.4** |
| Parameters | 1,170,340,608 | 1,170,340,608 |

On the unseen tasks E2D-1.2B beats Qwen3.5-4B-Base, gemma-4-E2B, SmolLM3-3B, Qwen3.5-2B and Qwen3-1.7B and ties
Phi-4-mini-instruct (3.8B). It ties a joint multi-task LoRA trained on the same data; its advantage is modularity.

[Model card on Hugging Face](https://huggingface.co/KenyaWashed/E2D-1.2B) ·
[Code (GitHub)](https://github.com/KenyaWashed/seperated_models/tree/autoresearch/e2d-1.2b) ·
[E2D paper (PDF)](https://github.com/KenyaWashed/seperated_models/blob/ccr-930d032e-oleun3/paper/main.pdf)

## Base model and license (check before any release)

- **Base:** `LiquidAI/LFM2-1.2B` (1.17B parameters), released under the **LFM Open License v1.0**. E2D-1.2B is a
  Derivative Work of it.
- Conditions to check:
  1. **Commercial use** is licensed only while the user's annual revenue is under USD 10,000,000 (Section 5 "Threshold").
     A Qualified Non-Profit Organization is exempt from the threshold only for non-commercial or research use.
  2. **Redistribution** (Section 4): ship a copy of the LFM Open License; mark modified files as changed; keep all
     copyright, patent, trademark and attribution notices; include any NOTICE file (none in the base repo as of
     2026-12-15).
  3. **Trademarks** (Section 7): no use of Liquid AI names or marks beyond describing the origin of the work; the name
     "E2D-1.2B" avoids the LFM product name.
  4. **Termination** (Section 11): any breach ends the license automatically.
  5. The training data licenses (BoolQ, ARC, OpenBookQA, SciQ, MMLU auxiliary train, WinoGrande, HellaSwag) also apply
     to the branches.

## Method (current E2D-1.2B pipeline)

1. **Branches.** Three LoRA adapters (rank 64, all linear layers; 1500 steps, batch 8) trained separately from
   LFM2-1.2B on the training splits of three task groups: reading (BoolQ), knowledge (ARC, OpenBookQA, SciQ, MMLU
   auxiliary train) and commonsense (WinoGrande, HellaSwag). Loss: multiple-choice cross-entropy over option
   log-likelihoods.
2. **Task vectors.** Each adapter gives tau_i = (alpha/r) B_i A_i on every adapted matrix.
3. **Composition: KnOTS-TIES** (arXiv 2410.19735). For each matrix, the SVD of the concatenated updates
   [tau_1 ... tau_k] = U S [V_1^T ... V_k^T] puts all branches in one shared basis U; the per-branch coefficients
   S V_i^T are merged with TIES (trim the smallest 20%, elect signs, average the agreeing entries).
4. **Healing by verified multi-teacher distillation with intermediate-layer targets (Depth-MOPD,
   arXiv 2612.28238).** The merged model is the student and the branches are the teachers. Each training item comes
   from one branch's own task group and is distilled only from that branch, and only when that branch answers it
   correctly (about 87% of items). The loss adds three terms: KL on the answer-option distribution, 0.1 times the token KL on the gold
   answer, and the normalised hidden-state MSE at layers 4, 8 and 12. Training runs 2000 steps of 8 items with LoRA rank 16 on the student, then adds the adapter
   to the merged weights (scripts/gpu/distill_merge.py, about 63 minutes on one T4).
   The result has exactly the base's parameter count (1,170,340,608).

Rounds and ablations are logged in `.auto/` on the branch. KnOTS-TIES was the only weight-merging rule that beat task
arithmetic on both splits; its gain comes mostly from TIES sign/trim conflict resolution. Distillation then recovers
most of the remaining gap to the single-branch ceiling: 3 distilled layers beat 7, and 2000 steps beat 600.

## Results (full protocol, Kaggle CPU)

Zero-shot log-likelihood accuracy (%), 500 items per task per split: visible = items 0-499, hidden = items 500-999
(MMLU: 500 random questions per split). ARC-C, ARC-E and HellaSwag report acc (not acc_norm). All models have the
base's parameter count.

**Visible split**

| Model | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean |
|---|---|---|---|---|---|---|---|
| LFM2-1.2B base | 48.2 | 78.8 | 58.4 | 64.4 | 57.2 | 42.2 | 58.20 |
| E2D: task arithmetic | 65.6 | 87.4 | 69.4 | 82.2 | 54.0 | 53.0 | 68.60 |
| E2D: KnOTS-TIES | 68.6 | 87.2 | 68.0 | 83.2 | 52.6 | 58.2 | 69.63 |
| E2D: KnOTS-TIES + Depth-MOPD | 67.8 | 88.0 | 67.8 | 84.4 | 57.6 | 65.6 | 71.87 |
| Control: multi-task LoRA r64 | 67.6 | 88.2 | 70.2 | 84.6 | 55.6 | 65.0 | 71.87 |
| Control: multi-task LoRA r192 | 65.4 | 86.6 | 69.2 | 85.0 | 53.2 | 63.8 | 70.53 |

**Hidden split**

| Model | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean |
|---|---|---|---|---|---|---|---|
| LFM2-1.2B base | 54.0 | 80.0 | 57.6 | 64.6 | 52.6 | 38.6 | 57.90 |
| E2D: task arithmetic | 67.2 | 87.2 | 67.4 | 84.2 | 52.0 | 51.2 | 68.20 |
| E2D: KnOTS-TIES | 67.8 | 86.6 | 67.2 | 84.8 | 53.2 | 59.4 | 69.83 |
| E2D: KnOTS-TIES + Depth-MOPD | 69.8 | 86.4 | 64.6 | 85.0 | 55.8 | 64.0 | 70.93 |
| Control: multi-task LoRA r64 | 69.0 | 87.0 | 66.0 | 85.6 | 52.0 | 63.8 | 70.57 |
| Control: multi-task LoRA r192 | 66.4 | 85.4 | 68.4 | 83.6 | 49.2 | 59.8 | 68.80 |

- **E2D-1.2B (KnOTS-TIES + Depth-MOPD)** gains +13.7 (visible) and +13.0 (hidden) mean points over LFM2-1.2B, and
  +2.2 / +1.1 over KnOTS-TIES alone. MMLU is no longer below the base on the visible split (57.6 vs 57.2).
- **Against plain joint training** (one multi-task LoRA on all three groups, balanced, 4500 steps = the branches'
  total): E2D-1.2B ties the r64 control (71.87 vs 71.87 visible, 70.93 vs 70.57 hidden), and weight merging alone
  (KnOTS-TIES, 69.63 / 69.83) is below it. The E2D model also used 2000 distillation steps with teacher passes, so
  its total compute is higher than the control's. E2D therefore does not win on accuracy at equal compute; its value is
  modular training: the branches are trained independently (different machines, times or data owners) and a branch
  can be added or replaced without retraining the others, at accuracy equal to joint training.
- A larger joint adapter (r192, the three branches' total size) is worse than r64 (69.67 mean over both splits).
- **Metric caveat.** These tables use acc for ARC-C and HellaSwag. With length-normalised acc_norm (the convention of
  docs/COMPARISON.md), HellaSwag for E2D-1.2B is 50.6 / 53.0 instead of 65.6 / 64.0, and the six-task means of
  KnOTS-TIES + Depth-MOPD and KnOTS-TIES alone are equal (69.8 / 69.1 vs 69.8 / 69.2). The distillation gain is real
  under the summed log-likelihood it was trained on, not under length normalisation.

## Further evaluations

- **Unseen tasks** (docs/HELDOUT.md): no branch trained on CommonsenseQA, Social IQa, QASC or PIQA. E2D-1.2B beats
  LFM2-1.2B by +4.8 (acc) / +6.0 (acc_norm) mean points (QASC +8.6, CSQA +5.8); PIQA is flat. Distillation is neutral
  here and the multi-task control is equal.
- **Newer and larger reference models** (docs/HELDOUT.md, same protocol): on the unseen tasks E2D-1.2B (61.6 / 65.8)
  beats Qwen3.5-4B-Base (57.2 / 58.4), gemma-4-E2B (60.9 / 63.8), SmolLM3-3B (57.7 / 59.8), Qwen3.5-2B and Qwen3-1.7B,
  and ties Phi-4-mini-instruct (63.6 / 66.0). On the six trained-on tasks it is below Phi-4-mini (71.0) and
  Qwen3.5-4B-Base (72.7), which lead on MMLU. 7-27B models (Qwen3.5-9B, OLMo-3-7B, LFM2.5-8B-A1B, Gemma 4 E4B and
  26B-A4B, Qwen3.6-27B) are queued.
- **Exclusive knowledge** (docs/EXCLUSIVE.md, after arXiv 2612.30467): of the training items only the commonsense
  branch learned, weight merging keeps 43% (task arithmetic) and 57% (KnOTS-TIES); Depth-MOPD restores 81%; joint
  multi-task training keeps 62%. Exclusive sets are small (13-24 items per branch).
- **Generation** (docs/GENERATION.md): IFEval (541 prompts, official scorer) prompt strict 59.1 vs 57.9 for the base,
  instruction strict 69.1 vs 68.1; GSM8K zero-shot CoT 65.5 vs 65.8. The multiple-choice branches did not damage the
  base's instruction following or math.
- **Deduction** (docs/DEDUCTION.md): ProofWriter depth-3 rises from 39.0 to 64.4 and generated depth 6-8 problems from 37.4 to 45.6
  without any deduction data (likely transfer from the BoolQ reading branch). A modular fourth branch trained on
  program-written deduction problems (after arXiv 2612.04365) is queued.
- **Light benchmark** on the full-budget branches (BoolQ / ARC-Easy / WinoGrande validation, 3 seeds of 100 items):
  task arithmetic 0.7989, KnOTS-TIES 0.8167, KnOTS-TIES + Depth-MOPD 0.8267 (7 layers 0.8233; 600 steps 0.8200),
  multi-task LoRA r64 0.8222, r192 0.8122; single-branch per-task ceiling 0.831.

## Requirements and usage

The full recipe (branches, KnOTS-TIES student, Depth-MOPD distillation, final dense model) with commands is in
`e2d/e2d12b/variants/README.md`. The composition code is `e2d/e2d12b/pipeline.py` (`build(base_id, adapter_dirs)`;
set `E2D_DISTILL_ADAPTER` to the distillation adapter directory when running outside Kaggle).

```bash
pip install torch "transformers>=5.24" datasets peft
git clone -b autoresearch/e2d-1.2b https://github.com/KenyaWashed/seperated_models && cd seperated_models
E2D_DISTILL_ADAPTER=out/adapter_distill_d3 python -m e2d.e2d12b.light_eval --base LiquidAI/LFM2-1.2B \
  --adapters out/adapter_reading,out/adapter_knowledge,out/adapter_common --out res.json
```

## Limitations

- The branches were trained on the training splits of the evaluated benchmarks.
- 500 items per task per split; a single-task difference under about 4 points is within noise (the mean over six
  tasks is tighter). One training seed per branch.
- The Depth-MOPD step needs the three branch adapters at merge time (teachers); the final model is a single dense
  checkpoint of the base's size.
- Generation was checked on IFEval and GSM8K only; safety, multilingual use and long-form quality were not evaluated.
- Part of the unseen-task gain may come from familiarity with the multiple-choice format rather than new knowledge.
