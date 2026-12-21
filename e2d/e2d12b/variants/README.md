# E2D-1.2B variants (status after the full-protocol evaluations of Dec 21)

UPDATE Dec 21: full protocol (six tasks, visible / hidden mean): KnOTS-TIES 69.63 / 69.83; KnOTS-TIES + Depth-MOPD
71.87 / 70.93 (beats KnOTS-TIES on both splits, so it is now the official `e2d/e2d12b/pipeline.py`); multi-task LoRA
r64 control 71.87 / 70.57 (ties E2D-1.2B); r192 control 70.53 / 68.80.
Before that, the official pipeline was KnOTS-TIES. The two files here scored higher on the light benchmark (BoolQ / ARC-Easy / WinoGrande validation, 3 seeds x
100 items, full-budget branches), but the gains are within seed noise. Full six-task evaluations are running; a
variant replaces `pipeline.py` only if it beats KnOTS-TIES on both splits by >= 0.5 mean points.

| File | What it is | Light score | vs KnOTS-TIES (0.8167 +- 0.0100) |
|---|---|---|---|
| `knots_depth_mopd.py` | KnOTS-TIES merge, then verified multi-teacher distillation from the branches with intermediate-layer targets (Depth-MOPD, arXiv 2612.28238): 2000 steps, layers 4/8/12, LoRA r16 added to the merged weights | 0.8267 +- 0.0265 (boolq .863 arc .883 wg .733) | +0.010, within noise |
| `multitask_lora_r64.py` | Control, not E2D: one LoRA r64 trained on all three task groups with balanced sampling, 4500 steps (= the three branches' total) | 0.8222 +- 0.0019 (boolq .843 arc .890 wg .733) | +0.006, within noise |

How to build them (both files expose `build(base_id, adapter_dirs)` like `pipeline.py`):
1. Branches: `scripts/gpu/task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 1500 --bs 8 --lora 64 --save_adapter`.
2. Depth-MOPD adapter: build the KnOTS-TIES model, save it, then
   `scripts/gpu/distill_merge.py --base LiquidAI/LFM2-1.2B --student <knots dir> --adapters <reading,knowledge,common> --steps 2000 --bs 8 --depth 4,8,12 --out adapter_distill_d3`.
   `knots_depth_mopd.py` looks for `adapter_distill_d3` (DISTILL constant) under /kaggle/input; change the glob for local use.
3. Multi-task control: `scripts/gpu/task_sft.py --base LiquidAI/LFM2-1.2B --group all --balance_groups --steps 4500 --bs 8 --lora 64 --save_adapter --out adapter_mtl64`.
Kaggle kernels for all of this: `scripts/kaggle/make_e2d12b_kernel.py` modes `experts`, `distill --variants "d3:4,8,12"`, `mtl`.
