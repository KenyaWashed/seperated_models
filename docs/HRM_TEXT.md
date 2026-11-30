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
