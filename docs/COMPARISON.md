# Small models on one protocol (visible split, Dec 15)

Zero-shot log-likelihood; ARC-C and HellaSwag acc_norm, others acc; 500 items per task (MMLU: 500 random items, seed 0).

| # | Model | Params | Type | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **E2D: LFM2.5-1.2B + 3 task experts (ours)** | 1.17B | merged experts | 67.2 | 87.6 | 67.0 | 82.6 | 58.2 | 58.8 | 70.2 |
| 2 | Qwen2.5-1.5B | 1.54B | base | 43.6 | 75.0 | 65.4 | 73.2 | 61.8 | 60.2 | 63.2 |
| 3 | LFM2.5-1.2B-Base | 1.17B | base | 49.2 | 77.4 | 57.6 | 72.8 | 56.8 | 52.6 | 61.1 |
| 4 | HRM-Text-1B | 1.18B | trained | 44.2 | 70.0 | 54.2 | 86.2 | 54.4 | 42.0 | 58.5 |
| 5 | LFM2.5-1.2B-Instruct | 1.17B | post-trained | 42.6 | 64.0 | 59.2 | 74.8 | 51.6 | 54.8 | 57.8 |
| 6 | Qwen3.5-0.8B-Base | 0.75B | base | 40.2 | 67.8 | 61.2 | 70.2 | 52.6 | 53.6 | 57.6 |
| 7 | Qwen3-0.6B-Base | 0.60B | base | 37.4 | 61.8 | 62.6 | 72.4 | 55.0 | 51.0 | 56.7 |
| 8 | OLMo-2-0425-1B | 1.48B | base | 40.4 | 71.4 | 64.2 | 65.2 | 37.6 | 60.0 | 56.5 |
| 9 | LFM2.5-350M-Base | 0.35B | base | 40.0 | 70.4 | 53.6 | 53.0 | 45.4 | 46.4 | 51.5 |
| 10 | Qwen3-0.6B | 0.60B | post-trained | 32.8 | 60.8 | 55.8 | 64.4 | 38.0 | 47.8 | 49.9 |
| 11 | LFM2.5-230M-Base | 0.23B | base | 33.4 | 58.8 | 56.8 | 59.8 | 44.0 | 43.8 | 49.4 |

Rank of ours per task: ARC-C #1, ARC-E #1, WG #1, BoolQ #2, MMLU #2, HS #3.

Caveats: our experts were fine-tuned on these benchmarks' training splits, which the base models were not; post-trained
models may have seen similar data. Published GPQA / IFEval numbers of small frontier models use chain-of-thought
generation and are not comparable with this protocol. LFM2.5-1.2B-Thinking, qvac/BotPsy-0.8B (kernel e2d-front-a,
running) and LiquidAI/LFM3-1.7B, tencent/Youtu-LLM-2B (e2d-front-b, queued) are pending.
