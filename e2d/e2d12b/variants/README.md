# E2D-1.2B variants (status Dec 23)

| File | What it is | Status |
|---|---|---|
| `knots_depth_mopd.py` | **E2D-1.2B**: KnOTS-TIES merge of the three task branches, then verified multi-teacher distillation from the branches with intermediate-layer targets (Depth-MOPD, arXiv 2612.28238): 2000 steps, hidden-state targets at layers 4/8/12, LoRA r16 added to the merged weights | **Official method.** Identical to `e2d/e2d12b/pipeline.py`. |
| `multitask_lora_r64.py` | Control, not E2D: one LoRA r64 trained on all three task groups with balanced sampling, 4500 steps (= the three branches' total) | Reference for equal-compute comparisons. |

Evidence for `knots_depth_mopd.py` against KnOTS-TIES alone, its base LFM2-1.2B and the joint control (details in
docs/MODEL_CARD.md and the linked docs):

| Evaluation | LFM2-1.2B | KnOTS-TIES | **KnOTS-TIES + Depth-MOPD** | Multi-task r64 |
|---|---|---|---|---|
| Six trained-on tasks, mean acc, visible / hidden | 58.20 / 57.90 | 69.63 / 69.83 | **71.87 / 70.93** | 71.87 / 70.57 |
| Same, acc_norm for ARC-C and HellaSwag | 60.2 / 60.5 | 69.8 / 69.2 | 69.8 / 69.1 | 70.0 / 69.0 |
| Held-out CSQA/SIQA/QASC/PIQA, mean acc / acc_norm | 56.8 / 59.8 | 61.4 / 66.8 | 61.6 / 65.8 | 61.8 / 66.4 |
| Commonsense-exclusive items retained (docs/EXCLUSIVE.md) | - | 57% | **81%** | 62% |
| IFEval prompt strict / GSM8K (docs/GENERATION.md) | 57.9 / 65.8 | pending | 59.1 / 65.5 | pending |
| ProofWriter depth-3 / generated depth 6-8 (docs/DEDUCTION.md) | 39.0 / 37.4 | 65.0 / 41.8 | 64.4 / 45.6 | pending |

Read: Depth-MOPD beats the weight merge on the six tasks under acc (the summed log-likelihood it optimises) but not
under acc_norm; it restores knowledge the merge drops (commonsense-exclusive items 57% -> 81%), keeps the base's
instruction following and math, and is neutral on held-out tasks. It ties joint multi-task training while using more
compute; E2D's advantage is modularity (independent branches, add or replace one without retraining the others).

## How to build E2D-1.2B locally
```bash
pip install torch "transformers>=5.24" datasets peft
# 1. three branches (GPU), adapters only
for g in reading knowledge common; do
  python scripts/gpu/task_sft.py --base LiquidAI/LFM2-1.2B --group $g --steps 1500 --bs 8 --lora 64 --save_adapter --out out/adapter_$g
done
# 2. KnOTS-TIES student, saved once
python - <<'PY'
import importlib.util, torch
from transformers import AutoTokenizer
spec = importlib.util.spec_from_file_location("knots", ".auto/candidates/09_knots.py"); k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
m = k.build("LiquidAI/LFM2-1.2B", ["out/adapter_reading", "out/adapter_knowledge", "out/adapter_common"])
m.half().save_pretrained("out/knots"); AutoTokenizer.from_pretrained("LiquidAI/LFM2-1.2B").save_pretrained("out/knots")
PY
# 3. Depth-MOPD distillation (GPU, ~1 h on a T4)
python scripts/gpu/distill_merge.py --base LiquidAI/LFM2-1.2B --student out/knots \
  --adapters out/adapter_reading,out/adapter_knowledge,out/adapter_common --steps 2000 --bs 8 --depth 4,8,12 --out out/adapter_distill_d3
# 4. the final dense model (KnOTS-TIES + distillation adapter), scored on the light benchmark
E2D_DISTILL_ADAPTER=out/adapter_distill_d3 python -m e2d.e2d12b.light_eval --base LiquidAI/LFM2-1.2B \
  --adapters out/adapter_reading,out/adapter_knowledge,out/adapter_common --out res.json
```
`build()` in `knots_depth_mopd.py` (= `pipeline.py`) finds the distillation adapter from `E2D_DISTILL_ADAPTER`, then
`out/adapter_distill_d3`, then /kaggle/input. Kaggle kernels for every step: `scripts/kaggle/make_e2d12b_kernel.py`
modes `experts`, `distill --variants "d3:4,8,12"`, `mtl`.
