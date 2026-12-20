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

1. **Branches.** Three LoRA adapters (rank 64, all linear layers; 1500 steps, batch 8) trained separately from
   LFM2-1.2B on the training splits of three task groups: reading (BoolQ), knowledge (ARC, OpenBookQA, SciQ, MMLU
   auxiliary train) and commonsense (WinoGrande, HellaSwag). Loss: multiple-choice cross-entropy over option
   log-likelihoods.
2. **Task vectors.** Each adapter gives tau_i = (alpha/r) B_i A_i on every adapted matrix.
3. **Composition: KnOTS-TIES** (arXiv 2410.19735). For each matrix, the SVD of the concatenated updates
   [tau_1 ... tau_k] = U S [V_1^T ... V_k^T] puts all branches in one shared basis U; the per-branch coefficients
   S V_i^T are merged with TIES (trim the smallest 20%, elect signs, average the agreeing entries); W = W_base + U @ merged.
   The result has exactly the base's parameter count (1,170,340,608).

Thirteen composition rules were tested with weak (150-step) branches in two autoresearch sessions (`.auto/` on the
branch has the log). On that light benchmark none beat task arithmetic beyond seed noise. The four best were then
re-run with full-budget branches on the full protocol below; KnOTS-TIES was the only rule that beat task arithmetic on
both splits.

Ablation (light benchmark on the full-budget branches, 3 seeds x 100 items of BoolQ / ARC-Easy / WinoGrande):
KnOTS-TIES 0.8167 +- 0.0100; TIES without the shared basis 0.8100 +- 0.0208; task arithmetic lam 0.5 0.7989 +- 0.0084;
task arithmetic lam 1.0 0.7844 +- 0.0184. Most of the gain comes from resolving sign conflicts and trimming (TIES); the
gain is not a change of scale; the shared SVD basis adds a little that is within noise at this sample size.

Further rounds on the full-budget branches (light benchmark; none beat KnOTS-TIES beyond noise, so the method is
unchanged): activation-aware TIES trimming 0.8133; verified multi-teacher distillation into the merge (each branch
teaches only its own task's items that it answers correctly) 0.8111; the same with intermediate-layer targets
(Depth-MOPD, arXiv 2612.28238) 0.8200; a 3000-step knowledge branch 0.8100; KnOTS-TIES 0.8167. The single-branch
per-task ceiling is 0.831, so the merge already recovers most of what the branches know.

## Results (full protocol, Kaggle CPU)

Zero-shot log-likelihood accuracy (%), 500 items per task per split: visible = items 0-499, hidden = items 500-999
(MMLU: 500 random questions per split). ARC-C, ARC-E and HellaSwag report acc (not acc_norm).

**Visible split**

| Model | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean |
|---|---|---|---|---|---|---|---|
| LFM2-1.2B (base) | 48.2 | 78.8 | 58.4 | 64.4 | 57.2 | 42.2 | 58.20 |
| Task arithmetic (lam 0.5) | 65.6 | 87.4 | 69.4 | 82.2 | 54.0 | 53.0 | 68.60 |
| E2D-Gram (RegMean anchored to TA) | 67.0 | 88.4 | 68.0 | 83.8 | 52.0 | 53.2 | 68.73 |
| Learned layer coefficients (AdaMerging) | 61.8 | 86.2 | 67.8 | 84.8 | 54.0 | 54.0 | 68.10 |
| **E2D-1.2B (KnOTS-TIES)** | **68.6** | 87.2 | 68.0 | 83.2 | 52.6 | **58.2** | **69.63** |

**Hidden split**

| Model | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean |
|---|---|---|---|---|---|---|---|
| LFM2-1.2B (base) | 54.0 | 80.0 | 57.6 | 64.6 | 52.6 | 38.6 | 57.90 |
| Task arithmetic (lam 0.5) | 67.2 | 87.2 | 67.4 | 84.2 | 52.0 | 51.2 | 68.20 |
| E2D-Gram (RegMean anchored to TA) | 68.2 | 85.6 | 66.4 | 86.0 | 51.8 | 51.0 | 68.17 |
| Learned layer coefficients (AdaMerging) | 64.0 | 87.0 | 66.0 | 85.0 | 53.0 | 53.0 | 68.00 |
| **E2D-1.2B (KnOTS-TIES)** | 67.8 | 86.6 | 67.2 | 84.8 | 53.2 | **59.4** | **69.83** |

E2D-1.2B gains +11.4 (visible) and +11.9 (hidden) mean points over the base, and +1.0 / +1.6 over task arithmetic;
most of the gain over task arithmetic is HellaSwag (+5.2 / +8.2). MMLU stays at or slightly below the base.

Light benchmark (weak 150-step branches; BoolQ / ARC-Easy / WinoGrande validation, 3 seeds x 100 items): base
0.6944 +- 0.0084, task arithmetic 0.7300 +- 0.0145, KnOTS-TIES 0.7356 +- 0.0102.

## Requirements and usage

```bash
pip install torch "transformers>=5.24" datasets peft
git clone -b autoresearch/e2d-1.2b https://github.com/KenyaWashed/seperated_models && cd seperated_models
# train the three branches (GPU), adapters only
for g in reading knowledge common; do
  python scripts/gpu/task_sft.py --base LiquidAI/LFM2-1.2B --group $g --steps 1500 --bs 8 --lora 64 --save_adapter --out out/adapter_$g
done
# compose with KnOTS-TIES (e2d/e2d12b/pipeline.py) and score on the light benchmark
python -m e2d.e2d12b.light_eval --base LiquidAI/LFM2-1.2B --adapters out/adapter_reading,out/adapter_knowledge,out/adapter_common --out res.json
```

## Limitations

- The branches were trained on the training splits of the evaluated benchmarks.
- 500 items per task per split; a single-task difference under about 4 points is within noise (the mean over six
  tasks is tighter). One training seed per branch.
- Multiple-choice scoring only; generation quality, safety and instruction following were not evaluated.
