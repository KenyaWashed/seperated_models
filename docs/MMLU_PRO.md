# MMLU-Pro

TIGER-Lab/MMLU-Pro test split: 1000 questions drawn at random (seed 0) across all 14 categories, up to 10 options,
zero-shot, scored by the log-likelihood of the answer letter in the MMLU template (scripts/gpu/evaluate.py, task
mmlu_pro). Chance is about 10%. The official leaderboard uses 5-shot chain of thought, so these numbers compare models
under this protocol only.

| Model | Params (B) | MMLU-Pro acc (%) |
|---|---|---|
| Qwen/Qwen3.5-0.8B-Base | 0.75 | 24.8 |
| **E2D-1.2B (ours)** | 1.17 | 30.2 |
| LiquidAI/LFM2.5-1.2B-Base | 1.17 | 29.7 |
| allenai/OLMo-2-0425-1B | 1.48 | 10.5 |
| Qwen/Qwen2.5-1.5B | 1.54 | 26.9 |
| Qwen/Qwen3-1.7B-Base | 1.72 | 29.3 |
| Qwen/Qwen3.5-2B-Base | 2.27 | 34.4 |
| HuggingFaceTB/SmolLM3-3B-Base | 3.08 | 31.8 |
| microsoft/Phi-4-mini-instruct | 3.84 | 36.6 |
| Qwen/Qwen3.5-4B-Base | 4.66 | 46.1 |

- E2D-1.2B (30.2) is above Qwen2.5-1.5B (26.9), Qwen3-1.7B-Base (29.3) and LFM2.5-1.2B-Base (29.7), close to
  SmolLM3-3B-Base (31.8), and below Qwen3.5-2B-Base (34.4), Phi-4-mini-instruct (36.6) and Qwen3.5-4B-Base (46.1).
- OLMo-2-0425-1B scores at chance (10.5): it puts most of its probability on one letter in this format.
- MMLU-Pro is knowledge-heavy; E2D-1.2B's branches did not add knowledge beyond MMLU's auxiliary train set, so its
  MMLU-Pro score tracks its base model. Rows for LFM2-1.2B (base), KnOTS-TIES and the multi-task control and the
  gemma-4-E2B re-run are pending.
