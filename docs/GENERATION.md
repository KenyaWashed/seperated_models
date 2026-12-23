# Generation benchmarks: does E2D-1.2B keep its base model's instruction following?

Greedy decoding with each model's own chat template, Kaggle CPU (scripts/gpu/gen_eval.py).
- IFEval: all 541 prompts, scored with lm-eval-harness's official IFEval code (lm_eval 0.4.13): prompt-level and
  instruction-level accuracy, strict and loose (Zhou et al. 2023, arXiv 2311.07911).
- GSM8K: first 200 test problems, zero-shot chain of thought ("finish with The answer is <number>"), exact match of the
  final number. A 10-hour budget per kernel cut LFM2-1.2B's run at 73 problems.

| Model | IFEval prompt strict | prompt loose | inst strict | inst loose | IFEval n | GSM8K acc | GSM8K n |
|---|---|---|---|---|---|---|---|
| LFM2-1.2B (E2D's base, instruction-tuned) | 57.9 | 60.6 | 68.1 | 70.4 | 541 | 65.8 | 73 |
| **E2D-1.2B (KnOTS-TIES + Depth-MOPD)** | 59.1 | 60.6 | 69.1 | 70.6 | 541 | 65.5 | 200 |

**E2D-1.2B keeps its base model's instruction following and math generation.** The branches were trained only on
multiple-choice log-likelihood, yet IFEval is unchanged to slightly higher (+1.3 prompt strict, +1.0 instruction strict;
within noise at 541 prompts) and GSM8K is the same (65.5% on 200 problems vs 65.8% on the 73 the base finished).
The LoRA branches and the merge did not damage generation.

Pending: multi-task LoRA control, KnOTS-only, LFM2.5-1.2B-Instruct and Qwen2.5-1.5B-Instruct rows.
