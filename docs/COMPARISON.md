# Small models on one protocol (visible split; table Dec 15, E2D-1.2B row added Dec 21)

Zero-shot log-likelihood; ARC-C and HellaSwag acc_norm, others acc; 500 items per task (MMLU: 500 random items, seed 0).

| # | Model | Params | Type | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **E2D: LFM2.5-1.2B + 3 task experts (ours)** | 1.17B | merged experts | 67.2 | 87.6 | 67.0 | 82.6 | 58.2 | 58.8 | 70.2 |
| 1b | **E2D-1.2B: LFM2-1.2B + 3 branches, KnOTS-TIES + Depth-MOPD (ours, Dec 21)** | 1.17B | merged + distilled branches | 70.6 | 88.0 | 67.8 | 84.4 | 57.6 | 50.6 | 69.8 |
| 2 | Qwen2.5-1.5B | 1.54B | base | 43.6 | 75.0 | 65.4 | 73.2 | 61.8 | 60.2 | 63.2 |
| 3 | LFM2.5-1.2B-Base | 1.17B | base | 49.2 | 77.4 | 57.6 | 72.8 | 56.8 | 52.6 | 61.1 |
| 4 | HRM-Text-1B | 1.18B | trained | 44.2 | 70.0 | 54.2 | 86.2 | 54.4 | 42.0 | 58.5 |
| 5 | LFM2.5-1.2B-Instruct | 1.17B | post-trained | 42.6 | 64.0 | 59.2 | 74.8 | 51.6 | 54.8 | 57.8 |
| 6 | Qwen3.5-0.8B-Base | 0.75B | base | 40.2 | 67.8 | 61.2 | 70.2 | 52.6 | 53.6 | 57.6 |
| 7 | Qwen3-0.6B-Base | 0.60B | base | 37.4 | 61.8 | 62.6 | 72.4 | 55.0 | 51.0 | 56.7 |
| 8 | OLMo-2-0425-1B | 1.48B | base | 40.4 | 71.4 | 64.2 | 65.2 | 37.6 | 60.0 | 56.5 |
| 9 | qvac/BotPsy-0.8B | ~0.75B | post-trained (agent) | 34.8 | 61.6 | 58.2 | 73.4 | 48.2 | 48.2 | 54.1 |
| 10 | LFM2.5-350M-Base | 0.35B | base | 40.0 | 70.4 | 53.6 | 53.0 | 45.4 | 46.4 | 51.5 |
| 11 | Qwen3-0.6B | 0.60B | post-trained | 32.8 | 60.8 | 55.8 | 64.4 | 38.0 | 47.8 | 49.9 |
| 12 | LFM2.5-230M-Base | 0.23B | base | 33.4 | 58.8 | 56.8 | 59.8 | 44.0 | 43.8 | 49.4 |
| 13 | LFM2.5-1.2B-Thinking | 1.17B | reasoning | 35.4 | 52.6 | 56.0 | 72.0 | 28.0 | 50.2 | 49.0 |
| 14 | LFM3-1.7B | 1.7B | reasoning/multimodal | 24.6 | 40.0 | 58.0 | 72.4 | 42.0 | 51.2 | 48.0 |
| 15 | Youtu-LLM-2B | 1.96B | reasoning/agent | 25.0 | 36.2 | 52.0 | 74.4 | 47.0 | 40.8 | 45.9 |

Rank of ours per task (15 models): ARC-C #1, ARC-E #1, WG #1, BoolQ #2, MMLU #2, HS #3.
E2D-1.2B (row 1b) against the 14 non-E2D models: #1 on ARC-C, ARC-E and WinoGrande; #2 on BoolQ (behind HRM-Text-1B
86.2) and on MMLU (behind Qwen2.5-1.5B 61.8); HellaSwag acc_norm 50.6 is mid-table (7 models higher). Its mean (69.8)
is +6.6 over the best base model in the table (Qwen2.5-1.5B, 63.2). With plain acc its HellaSwag is 65.6: the
distillation raised the summed log-likelihood (acc) but not the length-normalised score (acc_norm).

Held-out tasks (CSQA, SIQA, QASC, PIQA; none in the branches' training data): see docs/HELDOUT.md. E2D-1.2B
beats its base by +4.8 / +6.0 mean points (acc / acc_norm); frontier rows on the same tasks are being added there.

Newer and larger reference models (Qwen3 / Qwen3.5 / SmolLM3 / Phi-4-mini / Gemma 4, 1.7-5B) on the same protocol,
with held-out tasks: docs/HELDOUT.md, section "Frontier reference models". On the held-out tasks E2D-1.2B beats all of
them except Phi-4-mini-instruct (a tie); on the six trained-on tasks it is below Phi-4-mini and Qwen3.5-4B-Base.

Caveats:
- Our experts were fine-tuned on these benchmarks' training splits; the base models were not.
- Reasoning / chat models (LFM2.5-1.2B-Thinking, LFM3-1.7B, Youtu-LLM-2B) are trained to answer through a chat template
  and a chain of thought. Raw option log-likelihood does not measure that ability: LFM3-1.7B and Youtu-LLM-2B sit at
  chance on ARC-Challenge (~25%) here, while their published GPQA Diamond / IFEval numbers (CoT, generation) are high.
  Their rows say little about the models; a fair comparison needs each model's own chat template and generation.
- LFM3-1.7B was run with trust_remote_code (its modeling files were read first: torch/transformers/triton only).
