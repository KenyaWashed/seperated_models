# Is E2D-1.2B publishable? (assessment, Dec 24)

Question: can the LFM2-1.2B line (KnOTS-TIES, KnOTS-TIES + Depth-MOPD, multi-task LoRA r64, the per-item ΔNLL audit)
be turned into a method or model good enough for a conference paper? Short answer: **not in its current form**. The
evidence below comes from the results already in this repository. No new branch was started.

## 1. What the results actually show

Six trained-on tasks, visible + hidden pooled (1000 items per task, single training seed). The standard error is
unpaired; a paired test on item-level outputs would be tighter, but those outputs were not saved.

| Metric | Base | Task arithmetic | KnOTS-TIES | E2D-1.2B (KnOTS + Depth-MOPD) | Multi-task LoRA r64 |
|---|---|---|---|---|---|
| acc (ARC-C, HS as acc) | 58.05 | 68.05 | 69.73 | **71.40** | 71.22 |
| acc_norm (ARC-C, HS as acc_norm) | 60.35 | 69.12 | 69.50 | 69.47 | 69.50 |

| Difference | acc | acc_norm |
|---|---|---|
| E2D-1.2B − KnOTS-TIES | +1.67 (z = 2.1) | −0.03 (z = 0.0) |
| E2D-1.2B − multi-task r64 | +0.18 (z = 0.2) | −0.03 (z = 0.0) |
| KnOTS-TIES − task arithmetic | +1.68 (z = 2.1) | +0.38 (z = 0.5) |

- **Every gain between methods is metric-dependent.** Under length-normalised scoring, task arithmetic, KnOTS-TIES,
  E2D-1.2B and the joint LoRA sit within 0.4 points of each other. Under summed log-likelihood (the scoring the branches
  and the distillation were trained on), the gains are about 2 standard errors, from one seed, after many autoresearch
  rounds selected on the visible split. That is the profile of a result that does not replicate.
- **E2D-1.2B ties joint training** (+0.18) while using more compute: 2000 distillation steps with teacher passes on top
  of the branches.
- **The +13 points over the base come from fine-tuning on the training splits of the evaluated benchmarks** (BoolQ,
  ARC, OpenBookQA, SciQ, MMLU auxiliary train, WinoGrande, HellaSwag). Reviewers will read this as training on the
  benchmark. On the four unseen tasks (+4.8 acc), the joint multi-task LoRA gains the same, so this is transfer from
  multiple-choice fine-tuning, not an effect of E2D.
- **The comparisons with Qwen3.5-4B-Base, gemma-4-E2B, SmolLM3 and Phi-4-mini are not fair**: those models were not
  fine-tuned on multiple-choice commonsense data. They are fine for a model card, but they are not a paper claim.
- **IFEval and GSM8K are flat** (59.1 vs 57.9, 65.5 vs 65.8). That shows no damage to the base, but no gain either.
- **The exclusive-knowledge audit** (distillation restores 81% of commonsense-exclusive items vs 57% for KnOTS and 62%
  for joint training) is the most interesting signal. It rests on 13–24 items per branch (±10–20 points), and the
  direction for merging repeats arXiv 2612.30467, which already reports 29–47% retention for averaging.

## 2. Novelty against the closest work

| Candidate contribution | Closest work | Verdict |
|---|---|---|
| Method: KnOTS-TIES, then verified per-branch distillation with intermediate-layer targets | KnOTS (2410.19735), TIES/DARE/TSV, Depth-MOPD (2612.28238), MOPD-Bench (2612.36522) | Combines two published methods. "Merge, then heal by distilling from the branches" is a known pattern. No new mechanism. |
| Model: E2D-1.2B | LFM2-1.2B and LFM2.5-1.2B, Qwen3.5-2B | A LoRA fine-tune on benchmark training splits; ties a joint LoRA. Not a model contribution. |
| Finding: merging silently drops exclusive knowledge, distillation restores it | 2612.30467 | Replication plus one new observation (the restoration), on too few items to support a claim. |
| Finding: E2D matches joint training, so its value is modularity | BTM / c-BTM, model-soup and merging surveys | Already the consensus; the modularity claim itself is untested (no add- or replace-a-branch experiment yet). |

## 3. Venue

- **Main track (NeurIPS, ICLR, ACL, EMNLP): no.** There is no new method, the gains do not survive a change of metric,
  and the setup trains on the benchmarks.
- **Workshop (model merging / modularity / efficient post-training): possible only after the experiments in section 4,**
  framed as an empirical study rather than a method.
- **arXiv technical report: possible now**, if written honestly: the joint-training tie, the acc vs acc_norm caveat, and
  the audit as preliminary evidence.

## 4. What is missing for a workshop paper

1. **Variance.** At least 3 seeds for branch training and for distillation. Save item-level outputs and use paired
   tests (McNemar or paired bootstrap) instead of unpaired standard errors.
2. **Metric robustness.** Report acc, acc_norm and a generative format. Explain why the distillation gain exists only
   under summed log-likelihood; it likely sharpens option likelihoods without changing the ranking under length
   normalisation.
3. **Compute-matched controls.** A joint LoRA with the same total FLOPs as branches plus distillation (teacher passes
   included), and a "joint + extra steps" control.
4. **Away from benchmark training.** Train branches on non-benchmark data (domain corpora or instruction data) and
   evaluate on benchmarks, or make the unseen tasks the primary metric. Decontaminate the held-out tasks against the
   training data.
5. **A scaled exclusive-knowledge audit.** Thousands of items instead of 150 per branch, K = 3/4/6 branches, two base
   models (LFM2-1.2B plus Qwen2.5-1.5B or Qwen3.5-2B), confidence intervals, and ablations of the distillation recipe:
   no verification, no hidden-state targets, logit KL only.
6. **A test of the modularity claim.** Add or replace a branch (the queued 4-branch deduction run, e2d12b-f-pw-knots4)
   and compare cost and accuracy with retraining the joint model.
7. **Wider baselines.** DARE, TSV-M, Iso-C and other recent merges at equal settings; an on-policy distillation variant.

Estimated cost: about 25–40 Kaggle GPU-hours (seeds × variants × two bases), i.e. 1–2 weeks of the weekly quota
alongside Session 4.

## 5. The more promising route

The "Merge or MOPD at 2B" track (.auto/ideas.md, last section) has more novelty than the LFM2 line:
- it uses the 18 released MOPD-Bench GRPO teachers and compares training-free merges with the paper's MOPD numbers on
  single-turn and multi-turn agent tasks;
- MOPD-Bench reports that MOPD degrades on multi-turn agent tasks, so a merge that keeps those skills at zero training
  cost would be a new, citable finding.

The exclusive-knowledge audit transfers directly to that setting: which domain skills survive merging and which survive
distillation. If that track produces a clear result, it is the better basis for a workshop or main-track paper.
