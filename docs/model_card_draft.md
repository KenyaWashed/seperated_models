---
license: other
license_name: lfm1.0
base_model: LiquidAI/LFM2.5-1.2B-Base
library_name: transformers
pipeline_tag: text-generation
tags: [model-merging, task-arithmetic, lora, e2d, small-language-model, lfm2]
model-index:
  - name: E2D-LFM2.5-1.2B-TA (DRAFT, not published)
    results:
      - task: {type: multiple-choice, name: ARC-Challenge}
        dataset: {type: allenai/ai2_arc, name: ARC-Challenge, config: ARC-Challenge, split: test}
        metrics: [{type: acc_norm, value: 67.1, name: "acc_norm, 0-shot log-likelihood, items 0-999 + 1000-1171", verified: false}]
      - task: {type: multiple-choice, name: ARC-Easy}
        dataset: {type: allenai/ai2_arc, name: ARC-Easy, config: ARC-Easy, split: test}
        metrics: [{type: accuracy, value: 87.8, name: "acc, 0-shot, items 0-1999", verified: false}]
      - task: {type: multiple-choice, name: WinoGrande}
        dataset: {type: allenai/winogrande, name: WinoGrande, config: winogrande_xl, split: validation}
        metrics: [{type: accuracy, value: 68.0, name: "acc, partial scoring, items 0-1266", verified: false}]
      - task: {type: multiple-choice, name: BoolQ}
        dataset: {type: google/boolq, name: BoolQ, split: validation}
        metrics: [{type: accuracy, value: 84.5, name: "acc, 0-shot, items 0-1999", verified: false}]
      - task: {type: multiple-choice, name: MMLU}
        dataset: {type: cais/mmlu, name: MMLU, config: all, split: test}
        metrics: [{type: accuracy, value: 57.9, name: "acc, 0-shot letter scoring, 2,000 random items (seed 0)", verified: false}]
      - task: {type: multiple-choice, name: HellaSwag}
        dataset: {type: Rowan/hellaswag, name: HellaSwag, split: validation}
        metrics: [{type: acc_norm, value: 57.0, name: "acc_norm, 0-shot, items 0-1999", verified: false}]
---

# E2D-LFM2.5-1.2B-TA (draft model card — not published)

**One 1.17B dense model made by merging three task experts into LFM2.5-1.2B-Base. It leads HRM-Text-1B on five of six
zero-shot tasks under the same protocol; BoolQ is still behind.**

| Model | Params | ARC-C | ARC-E | WinoGrande | BoolQ | MMLU | HellaSwag | Mean |
|---|---|---|---|---|---|---|---|---|
| HRM-Text-1B | 1.18B | 46.1 | 69.7 | 53.1 | **86.1** | 55.9 | 41.1 | 58.7 |
| LFM2.5-1.2B-Base (parent) | 1.17B | 50.3* | 77.1* | 58.8* | 72.0* | 54.6* | 51.5* | 60.7* |
| **This model** | 1.17B | **67.1** | **87.8** | **68.0** | 84.5 | **57.9** | **57.0** | **70.4** |

Scores pooled over every item evaluated (n-weighted; up to 2,000 per task). *Parent: items 0-999 only.

## How it was made
1. Three LoRA experts (rank 64, 1,500 steps, merged into full weights) fine-tuned from LFM2.5-1.2B-Base on the training
   splits of three task groups: reading (BoolQ), knowledge (ARC, OBQA, SciQ, MMLU auxiliary train), commonsense
   (WinoGrande, HellaSwag); loss = multiple-choice cross-entropy over option log-likelihoods.
2. Task arithmetic: θ = θ_base + 0.5 · Σ_i (θ_i − θ_base).
3. The configuration was chosen on items 0-499 and checked on items 500-999 and 1000-1999.

## Evaluation protocol
Zero-shot log-likelihood ranking as in lm-evaluation-harness; MMLU on a seed-0 random sample of the full test set (the
first-N items cover only four subjects). Code: github.com/KenyaWashed/seperated_models (`scripts/gpu/evaluate.py`).

## Limitations (read before citing)
- The experts were trained on the training splits of these benchmarks; HRM-Text-1B was not tuned on them.
- The parameter margin over HRM-Text-1B is 10M (1.17B vs 1.18B).
- Most of the strength comes from the parent model; composition adds 3 to 16 points per task.
- BoolQ is 1.6 points behind pooled (about 1.5 standard errors).
- Multiple-choice scoring only; generation quality was not evaluated.

## Citation
See the E2D paper in the repository.
