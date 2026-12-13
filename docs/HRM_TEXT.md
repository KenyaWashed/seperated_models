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

## Task-specialised experts from one base + BTX (Kaggle e2d-sft, Dec 7) — first composition ahead of HRM-Text-1B on average
Three full fine-tunes of Qwen2.5-0.5B (1500 steps each, bs 8, lr 1e-5; loss = CE over options' summed log-probs + 0.1 LM)
on train splits of task groups: reading (BoolQ), knowledge (ARC, OBQA, SciQ, MMLU-aux), commonsense (WinoGrande, HellaSwag).
BTX: shared non-MLP weights averaged, 3 MLPs as top-2 MoE, routers trained 400 steps on all groups. 500 examples per task.

| model | params | ARC-C (norm) | ARC-E | WinoG | BoolQ | MMLU | HellaSwag (norm) | mean |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B (base) | 494M | 32.6 | 63.6 | 57.2 | 65.0 | 46.8 | 50.8 | 52.7 |
| HRM-Text-1B | 1183M | 44.2 | 70.0 | 54.2 | **86.2** | **53.8** | 42.0 | 58.4 |
| expert: reading | 494M | 30.0 | 48.2 | 59.2 | 80.4 | 27.2 | 49.8 | 49.1 |
| expert: knowledge | 494M | 51.0 | 77.0 | 59.2 | 44.0 | 43.8 | 51.0 | 54.3 |
| expert: commonsense | 494M | 37.0 | 67.4 | 64.8 | 66.0 | 42.0 | 36.0 | 52.2 |
| weight soup of the 3 | 494M | 45.6 | 74.8 | 62.4 | 75.4 | 45.0 | 53.2 | 59.4 |
| BTX, zero router, all 3 MLPs | 1122M | 45.4 | 75.0 | 62.2 | 75.4 | 45.0 | 53.4 | 59.4 |
| **BTX, trained top-2 router** | 1122M | **50.8** | **75.0** | **64.6** | 77.2 | 45.6 | 45.0 | **59.7** |
| multi-task SFT, 1500 steps (control) | 494M | 47.8 | 77.2 | 60.8 | 75.0 | 40.6 | 39.2 | 56.8 |
| multi-task SFT, 4500 steps (= experts' total compute) | 494M | 52.8 | 77.6 | 62.6 | 75.4 | 41.8 | 40.0 | 58.4 |

Multi-task control (e2d-sft-mtl): one model fine-tuned on all groups with the experts' total compute ties HRM (58.4);
the composed experts are 1.0 (soup) to 1.3 (BTX) points higher, so the margin over HRM comes from composition, not from
task SFT alone (SE of the 6-task mean ~0.9, so the difference is suggestive rather than conclusive).

BTX beats HRM-Text-1B on ARC-C, ARC-E, WinoGrande and HellaSwag-norm, loses BoolQ and MMLU; the mean is +1.3 (the
standard error per task at n=500 is ~2 points, so the mean gap is within noise). The weight soup (one 494M model) also
averages above HRM. Caveats: (i) the experts were trained on these benchmarks' train splits (in-distribution); HRM was
trained on general task-completion data. (ii) MMLU falls below the base (45.6 vs 46.8): MMLU-aux did not add knowledge.
(iii) HellaSwag acc_norm drops after MC training on summed log-probs (acc rises to 54.2), so the protocol favours the
unnormalised score for these models. Next: the multi-task control (one model fine-tuned on all groups, 4500 steps =
equal compute, and 1500 steps) in kernel e2d-sft-mtl; if it matches BTX, the gain is task SFT, not composition.

## Held-out experts (e2d-sft-x) and a stronger base (e2d-sft-q3, Qwen3-0.6B-Base), Dec 8
| model | params | ARC-C (norm) | ARC-E | WinoG | BoolQ | MMLU | HellaSwag (norm) | mean |
|---|---|---|---|---|---|---|---|---|
| HRM-Text-1B | 1183M | 44.2 | 70.0 | 54.2 | **86.2** | **53.8** | 42.0 | 58.4 |
| Qwen2.5-0.5B held-out experts, soup | 494M | 46.8 | 74.6 | 59.2 | 47.2 | 35.4 | 51.8 | 52.5 |
| Qwen2.5-0.5B held-out experts, BTX top-2 | 1122M | 44.2 | 72.6 | 59.2 | 47.8 | 34.0 | 51.8 | 51.6 |
| Qwen3-0.6B-Base | 596M | 37.4 | 61.8 | 62.6 | 72.4 | 48.4 | 51.0 | 55.6 |
| Qwen3-0.6B experts, **soup** | **596M** | 53.6 | 80.2 | 64.8 | 80.6 | 50.2 | 54.0 | 63.9 |
| Qwen3-0.6B experts, BTX top-2 | 1125M | 58.2 | 81.0 | 65.4 | 81.6 | 50.8 | 47.8 | 64.1 |
| Qwen3-0.6B experts, task arithmetic lam=0.5 | **596M** | 58.4 | 81.4 | 66.0 | 83.4 | 49.2 | 52.2 | **65.1** |
| Qwen3-0.6B experts, TIES (k=0.2) | 596M | 57.4 | 82.0 | 65.6 | 83.6 | 49.0 | 50.0 | 64.6 |
| Qwen3-0.6B experts, TSV-M | 596M | 59.2 | 81.4 | 65.6 | 83.6 | 49.2 | 48.0 | 64.5 |

MMLU on a random 2000-item sample over all 57 subjects (the table's MMLU column uses the first 500 items, 4 subjects):
task arithmetic lam=0.5 = 50.3, Qwen3-0.6B-Base = 52.2. Paired, first 500 of the same shuffle: HRM-Text-1B 54.4,
Qwen3-0.6B-Base 55.0, ta0.5 52.8. The base already ties HRM on MMLU; task vectors cost ~2 points. Under protocol R
(five tasks --limit 500, MMLU random 500) the thresholds are 44.2 / 70.0 / 54.2 / 86.2 / **54.4** / 42.0.

Held-out task experts do not transfer (BoolQ and MMLU formats are never trained). With in-distribution experts from
Qwen3-0.6B-Base, a single 0.6B soup beats HRM-Text-1B on four of six tasks and by 5.5 points on the mean; BoolQ and MMLU
remain behind.

### Protocol R, partial task arithmetic (Qwen3-0.6B experts; ARC-C n / ARC-E / WG / BoolQ / MMLU-random / HS n)

| Model | Params | ARC-C | ARC-E | WG | BoolQ | MMLU(R) | HS | wins |
|---|---|---|---|---|---|---|---|---|
| HRM-Text-1B | 1.18B | 44.2 | 70.0 | 54.2 | **86.2** | 54.4 | 42.0 | - |
| Qwen3-0.6B-Base | 0.60B | 37.4 | 61.8 | 62.6 | 72.4 | 55.0 | 51.0 | 3/6 |
| ta0.5 | 0.60B | 58.4 | 81.4 | 66.0 | 83.4 | 52.8 | 52.2 | 4/6 |
| ta0.5, base MLPs kept | 0.60B | 47.8 | 77.2 | 63.4 | 78.6 | **55.0** | 53.0 | **5/6** |
| ta0.5, base attention kept | 0.60B | 50.0 | 80.6 | 63.6 | 81.2 | 52.4 | 54.2 | 4/6 |
| ta0.5, base MLPs 8-19 kept | 0.60B | 52.4 | 79.0 | 64.4 | 80.6 | 54.2 | 52.0 | 4/6 |
| ta0.5, base MLPs 0-13 kept | 0.60B | 55.2 | 80.6 | 64.6 | 78.4 | 53.8 | 51.0 | 4/6 |
| ta0.5, base MLPs kept, reading MLP 0.5 | 0.60B | 47.4 | 76.6 | 62.6 | 82.2 | 53.6 | 52.8 | 4/6 |
| ta0.5, base MLPs kept, reading MLP top 10% | 0.60B | 47.2 | 76.8 | 63.0 | 82.2 | 53.6 | 52.2 | 4/6 |

All rows above are on the visible split (items 0-499); confirmation on the hidden split (items 500-999) is running.

Fisher merging (visible): experts only 54.6/81.4/65.8/82.6/52.0/47.0; with the base as a knowledge member
52.2/79.2/64.0/80.4/53.8/48.4; scaled x2 62.6/79.4/64.8/83.0/52.8/36.2.
Hidden split (items 500-999): keep_mlp 49.6/76.6/61.2/75.4/48.0/51.0; Qwen3-0.6B-Base 38.0/65.2/57.4/67.6/50.0/48.6;
HRM-Text-1B 46.6/67.2/52.6/86.0/54.8/42.2. keep_mlp leads on 4/6 on the hidden split (mean 60.3 vs 58.2).
Pooled MMLU over 1,000 random items: HRM 54.6, base 52.5, keep_mlp 51.5.

### LFM2.5-1.2B-Base experts (LoRA r64), task arithmetic lam 0.5 — 1.17B
| Split | Model | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | mean | wins |
|---|---|---|---|---|---|---|---|---|---|
| visible 0-499 | HRM-Text-1B | 44.2 | 70.0 | 54.2 | 86.2 | 54.4 | 42.0 | 58.4 | - |
| visible 0-499 | lfm_ta05 | 67.2 | 87.6 | 67.0 | 82.6 | 58.2 | 58.8 | 70.2 | 5/6 |
| hidden 500-999 | HRM-Text-1B | 46.6 | 67.2 | 52.6 | 86.0 | 54.8 | 42.2 | 58.2 | - |
| hidden 500-999 | LFM2.5 base | 51.4 | 76.8 | 60.0 | 71.2 | 52.4 | 50.4 | 60.4 | 4/6 |
| hidden 500-999 | **lfm_ta05** | **67.8** | **86.8** | **66.4** | **86.4** | **55.4** | **58.0** | **70.1** | **6/6** |

BoolQ (+0.4) and MMLU (+0.6) margins on the hidden split are within one standard error; a third split (1000-1999) is running.
| split3 1000-1999 | HRM-Text-1B | 50.0 | 70.7 | 52.1 | 86.1 | 57.1 | 40.1 | 59.4 | - |
| split3 1000-1999 | lfm_ta05 | 65.1 | 88.5 | 72.7 | 84.4 | 58.9 | 55.7 | 70.9 | 5/6 |

Pooled 0-1999: BoolQ 84.5 vs 86.1 (behind, ~1.5 SE); MMLU 57.9 vs 55.9. The robust result is 5/6.
