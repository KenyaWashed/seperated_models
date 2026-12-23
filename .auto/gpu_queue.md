# GPU queue and log (since Dec 23: no self-imposed cap, Kaggle's 30 GPU h/week account limit only; see .auto/prompt.md)

Format: order, command, why, expected outcome. Commands assume a Kaggle 2xT4 kernel cloned at branch
autoresearch/e2d-1.2b.

## Submitted
| When | Kernel | Command | Why | GPU h (est.) |
|---|---|---|---|---|
| 2026-12-15 | e2d12b-x | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 150 --bs 4 --lora 16 --save_adapter | branches for the benchmark (CPU queue full) | ~0.5 |
| 2026-12-18 | e2d12b-xfull | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 1500 --bs 8 --lora 64 --save_adapter (2xT4) | GPU queue #1, approved by the user on Dec 18 | ~2-3 |
| 2026-12-18 | e2d12b-x-lori | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 150 --bs 4 --lora 16 --lori --save_adapter | round 12 (LoRI-D branches, report step 3); light branches like baseline 2 | ~0.5 |
| 2026-12-18 | e2d12b-xfull (result) | | reading and common finished 1500 steps (train acc 0.975 / 0.80); knowledge crashed early on a transient sigstore TUF metadata error (the same code trained knowledge in e2d12b-x-lori an hour later) | ~0.85 used |
| 2026-12-19 | e2d12b-xfull-k | same as e2d12b-xfull with --groups knowledge (GPU1 only) | retrain the failed knowledge branch (done: 1500 steps, train acc 0.755, ~1.2 h); then .auto/kernels/e2d12b-f-ta05full with --src e2d12b-xfull,e2d12b-xfull-k | push refused on Dec 18 19:30 UTC (weekly GPU quota); pushed Dec 19 00:45 UTC after the reset | ~0.9 |

## Queued (not submitted; nothing passed the keep rule, so nothing qualifies for auto-submission)
Run order:
| Order | Idea | Command (Kaggle 2xT4, branch autoresearch/e2d-1.2b) | Why | Expectation | GPU h |
|---|---|---|---|---|---|
| 1 | Full-budget E2D-1.2B baseline | task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 1500 --bs 8 --lora 64 --save_adapter; then the HRM-suite eval (scripts/gpu/evaluate.py, ARC-C/ARC-E/WG/BoolQ/MMLU/HS, items 0-499 and 500-999) of task arithmetic lam 0.5 | the light branches (150 steps) are weak; every merge rule landed within noise of TA. Real numbers for the model card and a fair stage for merge rules | reproduces the LFM2.5 result pattern (large ARC/WG/HS gains over the base) on LFM2-1.2B | ~4 |
| 2 (DONE on CPU, Dec 19: 69.63 / 69.83 vs TA 68.60 / 68.20; KEPT as the E2D-1.2B method) | KnOTS-TIES at full budget | merge the order-1 adapters with .auto/candidates/09_knots.py and run the same eval | best light score (0.7356 +- 0.0102 vs 0.7300 +- 0.0145) and lowest seed std, but within noise | 0 to +1 point; confidence ~0.35 | ~1 (eval only) |
| 3 | Ensemble distillation at real budget | .auto/candidates/07_distill.py with DISTILL_STEPS=600, DISTILL_BS=8 on cuda (teachers fp16), after order 1 | 40 CPU steps barely moved the student | 0 to +2 points; confidence ~0.3 | ~1.5 |

## Queued after session 2 (Dec 19; below the auto-submit bar, need the user's go-ahead)
| Order | Idea | Command / plan | Why | Expectation | GPU h |
|---|---|---|---|---|---|
| 4 | Verified multi-teacher distillation into the KnOTS model (report step 4, MOPD-style) | student = KnOTS merge of the full-budget branches; each branch teacher supervises only its own task's train inputs and only items it answers correctly; KL on the answer-option distribution + small next-token KL; LoRA r16 on the student, 600 steps bs 8, merged back | measured headroom: own-branch beats KnOTS by +3.0 (BoolQ) and +1.7 (WinoGrande) | at most +1.4 mean light points (ceiling 0.831 < keep bar 0.8367); chance to pass the bar ~0.15, chance of a real full-protocol gain ~0.4 | ~1.5 |
| 5 | Stronger knowledge branch (branch-side) | task_sft.py --group knowledge --steps 3000 --bs 8 --lora 64 (more steps; same data) then KnOTS + light/full eval | knowledge branch is the weakest (train acc 0.755; alone it adds nothing on ARC over the merge) | +0.5 to +1.5 on ARC-C/MMLU; chance ~0.4 | ~2.5 |
| 6 | OSRM-style branch init (report step 3) | initialise each branch's LoRA A in the orthogonal complement of the other tasks' activation subspace, retrain the three full-budget branches, then KnOTS | reduces the conflicts TIES has to resolve; the TIES ablation shows conflicts are where the merge loses | 0 to +1; chance ~0.3 | ~3 |

## Approved by the user on Dec 20 ("thử theo hàng đợi các việc 4,5,6" + Depth-MOPD idea)
| When | Kernel | Command | Round | GPU h (est.) |
|---|---|---|---|---|
| 2026-12-20 | e2d12b-xk3k | task_sft.py --group knowledge --steps 3000 --bs 8 --lora 64 --save_adapter (queue #5) | R19: KnOTS with SRC=e2d12b-xfull,e2d12b-xk3k | ~2.5 |
| 2026-12-20 | e2d12b-dist | build KnOTS of the full-budget branches; GPU0: distill_merge.py (verified multi-teacher, output KL + 0.1 token KL, 600 steps x 8 items, LoRA r16); GPU1: same + Depth-MOPD hidden-state MSE at layers 4,8,12 (arXiv 2612.28238) | R16 (16_vmtd_out), R17 (17_depth_mopd): light measure with SRC=e2d12b-xfull,e2d12b-xfull-k,e2d12b-dist | ~2-3.5 |
| 2026-12-20 02:50 | e2d12b-xosrm | task_sft.py --group {reading,knowledge,common} --steps 1500 --bs 8 --lora 64 --osrm 96 --save_adapter (queue #6) | R18: KnOTS with SRC=e2d12b-xosrm | ~1.7 |
Week total if all run: ~1.2 used + ~7.7 = ~8.9 of the 12 h cap.
| 2026-12-20 | e2d12b-dist (v1 result) | | OOM on both T4s right after the KnOTS student was built: full-vocab fp32 logits for every position. Fixed (lm_head only at continuation positions, as in task_sft); re-push when a GPU slot frees | ~0.2 used |
| 2026-12-20 04:20 | e2d12b-xk3k (result) | | done: knowledge 3000 steps, train acc 0.8725 (1500-step branch: 0.755); R19 light measure pushed (SRC=e2d12b-xfull,e2d12b-xk3k) | ~2.4 used |
| 2026-12-20 04:20 | e2d12b-xosrm v2 | | v1 failed: cusolver eigh did not converge on the covariances (all three branches); fixed with CPU float64 eigh + 1e-6 ridge; re-pushed | ~0.3 used by v1 |
| 2026-12-20 04:20 | e2d12b-dist v2 | | re-pushed with the memory fix | |
| 2026-12-20 05:55 | e2d12b-dist v2 (result) | | done: both variants 600 steps x 8 verified items in ~19 min on one T4 each; verified fraction ~0.86; final option KL ~0.03, token KL ~0.05, Depth-MOPD hidden MSE (normalised) ~0.03; R16/R17 light measures pushed | ~0.4 used |
| 2026-12-20 07:30 | e2d12b-xosrm v2 (result) | | trained all 1500 steps but loss NaN in all three branches (train acc 0.23-0.38); R18 logged as crash; not retried | ~1.6 used |
Week total so far: ~6.1 GPU h of 12.

## Order for the next session (after session 2)
| Order | Idea | Why | GPU h |
|---|---|---|---|
| 1 | Depth-MOPD at a real budget: 2000 steps, layers 2/4/6/8/10/12/14, plus KL; then full-protocol eval | best light result of session 2 (0.8200); beats output-only distillation at equal steps | ~1.5 |
| 2 | Joint KnOTS + distillation from teachers whose own score beats the merge per task only (BoolQ, WinoGrande) | ARC already gains from the merge; distilling it costs | ~1 |
| 3 | OSRM debug: one branch, 100 steps, log every 10 steps, LoRA forward in fp32 | find where the NaN starts before any full retry | ~0.3 |
| 4 | Multi-task LoRA control (one adapter on all three task groups, same total steps) | needed to show E2D composition beats plain joint training at equal compute | ~2.5 |

## Session 3 (Dec 21; user: "chạy Depth-MOPD 2000 bước và đối chứng LoRA đa task")
| When | Kernel | Command | Use | GPU h (est.) |
|---|---|---|---|---|
| 2026-12-21 | e2d12b-dist2k | KnOTS student; GPU0 distill_merge.py --steps 2000 --depth 2,4,6,8,10,12,14 (adapter_distill_d7); GPU1 --steps 2000 --depth 4,8,12 (adapter_distill_d3) | R20 Depth-MOPD at budget + layer-count ablation | ~1.3 |
| 2026-12-21 | e2d12b-mtl | task_sft.py --group all --balance_groups --steps 4500 --bs 8 --lora {64 on GPU0, 192 on GPU1} --save_adapter | multi-task control at equal total steps (r64 = one branch's size, r192 = the three branches' total size) | ~2.8 |
Week total if both finish: ~6.5 + ~4.1 = ~10.6 of 12.
| 2026-12-21 05:20 | e2d12b-dist2k (result) | | done: 2000 steps each, ~63 min per T4; final option KL ~0.03-0.04, token KL ~0.03, hidden MSE ~0.020 (from ~0.03 at 600 steps), verified ~0.87; light measures pushed | ~1.2 used |
| 2026-12-21 06:55 | e2d12b-mtl (result) | | done: 4500 steps; r64 train acc 0.815 (10261 s), r192 0.833 (10644 s); light + full evals pushed | ~3.0 used |
Week total: ~10.7 GPU h of 12. No more GPU jobs this week.
| 2026-12-22 03:00 | e2d12b-ref-m | evaluate.py on 6 reference models (1.7-5B) x 11 tasks, 2 x T4 | frontier comparison (user request) | ~1 (week total ~11.7 of 12) |
| after Sat Dec 26 reset | e2d12b-ref-l, e2d12b-ref-xl | 7-10B fp16 sharded; 27B/26B-A4B NF4 | frontier comparison | ~2 + ~3 |
| after Sat Dec 26 reset | e2d12b-xalloc | task_sft --alloc_self 0.5, 3 branches x 1500 steps | Allocation Law test (arXiv 2612.30467) | ~1.7 |
| after Sat Dec 26 reset | e2d12b-xded | task_sft --group deduction, 1500 steps | modular 4th branch, program-written deduction (arXiv 2612.04365) | ~0.9 |
Next week plan: ref-l ~2 + ref-xl ~3 + xalloc ~1.7 + xded ~0.9 = ~7.6 of 12.
| 2026-12-23 03:40 | e2d12b-ref-mp, e2d12b-f-mp-e2d | MMLU-Pro (1000 items) for 10 reference models and E2D-1.2B | user: "đo mmlu-pro trên gpu đi nếu nó còn trống" | ~0.5 |
| 2026-12-23 04:25 | e2d12b-ref-mp (result) | | done: MMLU-Pro for 9 reference models; gemma-4-E2B OOM (262k vocabulary x 16 sequences) -> re-run kernel e2d12b-ref-mp2 with --bs 2 | ~0.3 |
| 2026-12-23 04:25 | e2d12b-xded | task_sft --group deduction 1500 steps | 4th modular branch | ~0.9 |
