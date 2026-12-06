# Target: HRM-Text-1B (sapientinc/HRM-Text, arXiv 2605.20613)

| | params | training compute | GSM8K | MATH | DROP | MMLU | ARC-C | HellaSwag | WinoGrande | BoolQ |
|---|---|---|---|---|---|---|---|---|---|---|
| HRM-Text-1B (reported) | ~1B | 16 H100 x 46 h (~$1.5k) | 84.7 | 56.5 | 82.3 | 60.7 | 81.9 | 63.4 | 72.4 | 86.2 |

Architecture (config): 16 layers, width 1536, *recurrent* H/L modules (H_cycles=2, L_cycles=3), prefix-LM, vocab 65k,
trained on curated "task completion" data. Natively supported in transformers >= 5.24 (`hrm_text`).

**Fair comparison.** `scripts/gpu/evaluate.py` scores every model the same way: 0-shot log-likelihood with lm-eval-harness
conventions. Prefix-LMs such as HRM-Text are scored with the context as the bidirectional prefix (`token_type_ids=1`).
Benchmarks: ARC-C/E, WinoGrande, BoolQ, MMLU and HellaSwag (GSM8K/MATH generation: to do). Reported numbers from
different protocols are not comparable, so HRM-Text-1B is re-scored with our code (`scripts/kaggle/make_bench_kernels.py`).

**Compute reality.** HRM-Text-1B used ~740 H100-hours. The free Kaggle quota is ~30 T4-hours per week, about 1/100 of
that compute, so training a 1B model from scratch that beats it everywhere is out of reach. Our angles are:
(1) quality per unit of training compute, and growing a large model from independently trained small pieces on free
hardware (E2D);
(2) composing existing open small models through the E2D exact merge, keeping the total parameter count fixed;
(3) HRM's own lever is depth recurrence, and it is complementary to E2D (width composition). A recurrent E2D
(merged experts looped H/L-style) is a candidate next stage.

## Reference results under OUR protocol (scripts/gpu/evaluate.py, 0-shot log-likelihood, first 500 examples per task)
Kaggle CPU kernel `e2d-bench-small`; raw: `results/bench_ref/small.json`. Sanity: Qwen2.5-0.5B MMLU 46.8 (published 47.5),
HellaSwag acc_norm 50.8 (published 52.1), so the evaluator reproduces published 0-shot numbers.

| model | params | ARC-C (norm) | ARC-E | WinoG | BoolQ | MMLU | HellaSwag (norm) |
|---|---|---|---|---|---|---|---|
| GPT-2 | 124M | 20.8 | 42.2 | 53.2 | 50.0 | 21.8 | 40.0 |
| SmolLM2-360M | 362M | 37.8 | 70.0 | 59.0 | 62.2 | 24.2 | 54.6 |
| Qwen2.5-0.5B | 494M | 32.6 | 63.6 | 57.2 | 65.0 | 46.8 | 50.8 |
| HRM-Text-1B | 1183M | 44.2 | 70.0 | 54.2 | **86.2** | **53.8** | 42.0 |
| E2D: Qwen2.5-0.5B + Instruct, ensemble (exact merge, 0 steps) | 1331M | 33.4 | 64.2 | 56.2 | 68.4 | 46.2 | 52.4 |
| E2D: + cross connectors r64, healed 1500 steps on WikiText-103 | 1331M (+70M) | 31.6 | 60.8 | **59.0** | 65.4 | 38.0 | 46.8 |
| E2D: + diagonal-only control, same params/steps | 1331M (+70M) | 29.8 | 61.0 | 57.0 | 62.8 | 36.8 | 45.8 |
| E2D v5: cross r64, healed 1500 steps on WikiText-103 + self-distillation (λ=1) | 1331M (+70M) | 30.8 | 63.6 | 57.4 | 67.0 | 44.0 | 50.0 |
| E2D v5: diagonal-only control, same recipe | 1331M (+70M) | 31.0 | 63.0 | 56.8 | 63.0 | 41.6 | 51.0 |
| E2D: Qwen3-0.6B-Base + Qwen3-0.6B, ensemble (exact merge) | 1584M | 32.8 | 61.6 | 59.2 | 69.2 | 40.0 | 49.6 |
| Qwen2.5-0.5B-Instruct (same run) | 494M | 33.4 | 63.4 | 57.4 | 67.6 | 45.2 | 51.2 |

(500 examples per task; the Qwen2.5-0.5B row above was evaluated earlier, and the same run gives 32.4/63.6/57.0/65.2/46.2/50.8.)
Healing on WikiText-103 lowered the in-domain loss (2.591 -> 2.340 cross, 2.356 diag) but caused FORGETTING on knowledge
tasks (MMLU -8). Connectors beat the diagonal control on every task. Next run (v4): self-distillation from the
ensemble (the merged model with connectors off) to keep the members' knowledge.

HRM-Text-1B under this protocol is far below its reported numbers (ARC-C 81.9, MMLU 60.7, HellaSwag 63.4, WinoGrande 72.4).
Its strong points are BoolQ and MMLU. On HellaSwag and WinoGrande, SmolLM2-360M is better. Raw: `results/bench_ref/hrm.json`.
Targets for our ~1B pretrained merge (e2d-hfmerge): ARC-C > 44.2, ARC-E > 70.0, WG > 54.2, BoolQ > 86.2, MMLU > 53.8, HS > 42.0.

**v5 (Dec 6):** self-distillation from the merged model with connectors off (= the ensemble), same WikiText-103 data
(no suite mix), cut forgetting: MMLU 38.0 -> 44.0, BoolQ 65.4 -> 67.0, ARC-E 60.8 -> 63.6. Cross again beats diag
(5/6 tasks). But the healed model still does not beat the plain ensemble except on WinoGrande (57.4 vs 56.2), so the
exact merge itself remains the best pretrained composition at this scale. Vs HRM-Text-1B: ahead on WG and HellaSwag,
behind on ARC, BoolQ, MMLU. Raw: `results/hfmerge/qwen25_05b_x2_v5.jsonl`.

**Qwen3 (Dec 6):** the exact merge of Qwen3-0.6B-Base + Qwen3-0.6B scores 32.8/61.6/59.2/69.2/40.0/49.6 (weaker MMLU
than the Qwen2.5 pair). Healing OOMed on T4 (1.58B merged, T=1024 logits); not re-run, since pretrained healing has
not beaten the plain ensemble so far and GPU is reserved for promising full-mode runs. Fix if needed: --T 512.

## Pretrained BTX probe (CPU, LM loss in nats/token; WikiText-103 test / Python stdlib code, 24 x 512 tokens)
| model | WikiText | code |
|---|---|---|
| Qwen2.5-0.5B | 2.862 | 1.708 |
| Qwen2.5-0.5B-Instruct | 2.965 | 1.744 |
| Qwen2.5-Coder-0.5B | 2.977 | 1.583 |
| soup(Base, Instruct, Coder) | 3.805 | 2.395 |
| BTX zero-router(Base, Instruct, Coder) | 3.633 | 2.144 |
| soup(Base, Instruct) | 2.889 | 1.716 |
| BTX zero-router(Base, Instruct) | 2.888 | 1.716 |
The Coder model (long continued pre-training) has drifted too far from the base for weight averaging: averaging its
attention destroys the model, even when all three MLPs are kept. Base + Instruct are still compatible, but sit between
their members and add no knowledge. So BTX on public family members cannot close the HRM gap (BoolQ / ARC / MMLU);
components would need new, complementary knowledge AND stay close to a common ancestor (short task-specialised
fine-tunes of one base), or be concatenated (E2D) instead of averaged.
