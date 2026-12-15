---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: LiquidAI/LFM2-1.2B
library_name: transformers
pipeline_tag: text-generation
language: [en]
tags: [e2d, ensemble-to-dense, model-merging, task-arithmetic, lora, lfm2]
---

# E2D-1.2B (DRAFT, not published)

**E2D-1.2B is one dense model built from LiquidAI/LFM2-1.2B with E2D (Ensemble-to-Dense): task branches are trained
separately as LoRA adapters and composed into a single model of the base's size.** This card is a draft; nothing has
been uploaded to Hugging Face.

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

1. **Branches.** Three LoRA adapters (rank 16, all linear layers) trained separately from LFM2-1.2B on the training
   splits of three task groups: reading (BoolQ), knowledge (ARC, OpenBookQA, SciQ, MMLU auxiliary train) and
   commonsense (WinoGrande, HellaSwag). Loss: multiple-choice cross-entropy over option log-likelihoods.
2. **Task vectors.** Each adapter gives tau_i = (alpha/r) B_i A_i on every adapted matrix.
3. **Composition.** Task arithmetic: W = W_base + 0.5 * sum_i tau_i. The result has exactly the base's parameter count.

Ten alternative composition rules were tested in an autoresearch session (DARE, Model Breadcrumbs, Consensus/TALL,
Model Stock, PCB, Iso-C, ensemble distillation, orthogonality-adjusted task arithmetic, KnOTS, B-space calibration);
see `.auto/` on the branch for the log and reasons. None beat task arithmetic by more than the seed noise; the best,
KnOTS (arXiv 2410.19735), scored 0.7356 +- 0.0102 against 0.7300 +- 0.0145 and is queued for a full-budget check.

## Results (light benchmark, Kaggle CPU)

BoolQ (validation 2000-3269), ARC-Easy (validation), WinoGrande (validation 1000-1266); 100 items per task per seed,
three seeds; zero-shot log-likelihood. Light branches: 150 training steps each.

| Model | Score (mean +- std over seeds) |
|---|---|
| LFM2-1.2B (base) | 0.6944 +- 0.0084 |
| **E2D-1.2B (light branches)** | **0.7300 +- 0.0145** |

Full-budget numbers for this base are not available yet. The closest full-budget result in the research log uses
LFM2.5-1.2B-Base: 67.1 / 87.8 / 68.0 / 84.5 / 57.9 / 57.0 on ARC-C / ARC-E / WinoGrande / BoolQ / MMLU / HellaSwag
(pooled over up to 2,000 items per task).

## Requirements and usage

```bash
pip install torch "transformers>=5.24" datasets peft
git clone -b autoresearch/e2d-1.2b https://github.com/KenyaWashed/seperated_models && cd seperated_models
# train the three branches (GPU), adapters only
for g in reading knowledge common; do
  python scripts/gpu/task_sft.py --base LiquidAI/LFM2-1.2B --group $g --steps 150 --bs 4 --lora 16 --save_adapter --out out/adapter_$g
done
# compose and score on the light benchmark
python -m e2d.e2d12b.light_eval --base LiquidAI/LFM2-1.2B --adapters out/adapter_reading,out/adapter_knowledge,out/adapter_common --out res.json
```

## Limitations

- The branches were trained on the training splits of the evaluated benchmarks.
- Light benchmark only (300 items per task across seeds); differences under about 0.03 are within noise.
- Multiple-choice scoring only; generation quality, safety and instruction following were not evaluated.
