# Autoresearch: E2D-1.2B (Ensemble-to-Dense on LFM2-1.2B)

## Objective
Develop E2D into its own model, E2D-1.2B, built on `LiquidAI/LFM2-1.2B`: branches trained separately (LoRA task
branches) are composed into ONE dense model of the base's size. Every kept change must be a method that can be
described in the paper (a merge rule, a composition step, a training step), not a hyper-parameter tweak.

## Metrics
- **Primary**: `score` (mean accuracy over seeds of the light benchmark, higher is better). See `.auto/benchmark.md`.
- **Secondary**: `std` (seed std), `time_s` (Kaggle kernel wall time).

## How to Run
`.auto/measure.sh` prints one line `score=... std=... time_s=...` once the Kaggle CPU kernel for the current
`e2d/e2d12b/` code has finished; before that it pushes/polls and exits 3 (PENDING). Results are cached in
`.auto/results/<hash>.json` (hash of `e2d/e2d12b/*.py`). For the runtime: `bash .auto/measure.sh | tr ' ' '\n' | sed 's/^/METRIC /'`.

## Files in Scope
- `e2d/e2d12b/pipeline.py`: `merge()` and `build()`, the E2D-1.2B composition method (what rounds change).
- `e2d/e2d12b/*.py`: new method modules (e.g. distillation).
- `.auto/*.md`: session notes.

## Off Limits
- `e2d/e2d12b/light_eval.py` and `.auto/benchmark.md` (the benchmark is frozen).
- Any other branch (read only). No Hugging Face uploads. No tokens in code or logs.
- This machine runs no training or evaluation; everything runs on Kaggle.
- GPU policy (relaxed by the user, Dec 15): branch training for the benchmark runs on a Kaggle GPU kernel. A GPU job
  for a kept idea may be submitted without asking when its light gain is >= 1 x std over baseline 2 or the estimated
  chance of a full-scale gain is >= 0.5; every job is logged in `.auto/gpu_queue.md` (command, reason, expectation,
  GPU hours). Cap: 12 GPU hours per week for this session. Light evaluation stays on Kaggle CPU.

## Constraints
- At most 10 rounds, then stop and report.
- Keep only if score - baseline2 > 2 x max(std_candidate, std_baseline2); discarded ideas are logged with the reason.
- Branch: `autoresearch/e2d-1.2b` (from main).

## What's Been Tried
Baselines: B1 LFM2-1.2B 0.6944 +- 0.0084; B2 task arithmetic 0.7300 +- 0.0145 (keep threshold ~0.759).
- R1 DARE 0.7200 +- 0.0203: discard. Low-rank LoRA task vectors have little redundancy; random drop adds noise.
- R2 Model Breadcrumbs 0.7178 +- 0.0096: discard. Cutting the top-1% outliers removes useful signal.
- R3 Consensus/TALL 0.7244 +- 0.0184: discard (within noise). Branches on different tasks share few entries.
- R4 Model Stock 0.6944: discard. Near-orthogonal task vectors give t ~ 0, i.e. the base model.
Lesson so far: sparsifying or reweighting entries of small LoRA task vectors does not help; what is left to test
changes the composition itself (spectrum: Iso-C; per-entry competition: PCB; distillation into the dense model).
- R5 PCB 0.6956 +- 0.0084: discard (weights collapse to ~0: base model).
- R6 Iso-C 0.7233 +- 0.0153: discard (little spectral imbalance in a sum of rank-16 updates).
- R7 ensemble distillation (40 CPU steps) 0.7244 +- 0.0150: discard; too few steps to move the student (GPU queue, low priority).
- R8 orthogonality-adjusted TA 0.7300 +- 0.0167: discard (= B2). Raising the effective lambda from 0.5 to ~1 changes
  nothing at this branch strength: the global scale is not the bottleneck.
- R9 KnOTS-TIES 0.7356 +- 0.0102: discard (best of the session, +0.0056 < 2 std; merge 1.8x slower).
- R10 B-space calibration 0.7289 +- 0.0195: discard (branches share few B directions).
SESSION STOPPED after 10 rounds (user limit). No change beat task arithmetic beyond noise on light branches.
Conclusion: with weak (150-step) rank-16 branches the merge rule is not the bottleneck; branch strength is. Next
step is GPU queue #1 (full-budget branches), then re-test the best rule (KnOTS) at full strength.

## Session 2 (Dec 18; plan = reports/Tổng hợp phương pháp E2D.md; max 10 rounds R11-R20)
Diagnostics (not rounds): oracle_reading (only the reading branch, lam 1) 0.7267 +- 0.0219 overall; oracle_knowledge
0.7033 +- 0.0120 (boolq .69 arc .86 wg .56); oracle_common 0.7011 +- 0.0227 (boolq .70 arc .84 wg .56). Each
branch alone barely beats the base (0.6944): the branches are weak, TA (0.7300) already sums most of what they add. Per-task numbers come from the RESJSON line the light kernels now print.
- R11 E2D-Gram (RegMean on train-split activations, Gram shrunk 0.9 to its diagonal, anchored to TA) 0.7400 +- 0.0067:
  discard (+0.010 < 0.029 bar), but the best light score so far and the lowest seed std.
- R12 LoRI-D branches (frozen A) + TA 0.7222 +- 0.0164: discard (frozen A costs capacity at 150 steps; the branches
  barely interfere, so less interference buys nothing).
- R13 layer-wise learned coefficients (AdaMerging supervised, 3x17 scalars on 120 train-split items) 0.7389 +- 0.0135:
  discard (+0.009). Learned lambdas rise above 0.5 (branch means 0.73 / 0.81 / 0.64); reading is high in layers 0-9
  and ~0.5 in 10-15, knowledge high in 0-2 and 9-14, common ~0.6 everywhere. LAMBDA rows (reading, knowledge, common;
  layers 0-15, then non-layer keys):
  [0.792,0.801,0.781,0.696,0.867,0.93,0.88,1.015,1.051,0.786,0.59,0.486,0.545,0.583,0.54,0.625,0.5]
  [1.033,1.101,0.912,0.809,0.643,0.679,0.65,0.71,0.742,0.973,1.021,0.751,0.866,0.792,1.001,0.581,0.5]
  [0.764,0.463,0.571,0.513,0.627,0.653,0.717,0.671,0.55,0.756,0.63,0.6,0.578,0.677,0.936,0.692,0.5]
Pattern after R11-R13: the two rules that use data (E2D-Gram, learned coefficients) give the only consistent gains
(+0.009 / +0.010, lowest std), but no light result clears the bar with 150-step branches. Next: full-budget tests.
Full budget: e2d12b-xfull reading/common done, knowledge crashed (transient); retrain e2d12b-xfull-k done (train acc 0.755); e2d12b-f-ta05full (TA) pushed Dec 19 02:40, plus full-budget
full evals of the best rules: e2d12b-f-gramfull (R11), e2d12b-f-adamfull (R13), e2d12b-f-knotsfull (R9, GPU queue #2 run
on CPU). Compare with .auto/results/full_lfm2base.json; a rule that beats TA on both splits is the E2D-1.2B method.
Full eval of LFM2-1.2B (base, .auto/results/full_lfm2base.json) visible: ARC-C 48.2 ARC-E 78.8 WG 58.4 BoolQ 64.4
MMLU 57.2 HS 42.2 (acc); hidden: 54.0 80.0 57.6 64.6 52.6 38.6.

### Full-budget results (Dec 19; full protocol, 500 items per task per split; acc %)
| Rule | visible mean | hidden mean | note |
|---|---|---|---|
| LFM2-1.2B base | 58.20 | 57.90 | |
| TA lam 0.5 | 68.60 | 68.20 | |
| E2D-Gram (R11) | 68.73 | 68.17 | = TA |
| Learned coefficients (R13) | 68.10 | 68.00 | ARC-C -3.8 / -3.2 vs TA |
| KnOTS-TIES (R9) | 69.63 | 69.83 | +1.0 / +1.6 vs TA, mostly HellaSwag (+5.2 / +8.2) |
KEEP (R14 entry in the log): KnOTS-TIES becomes the E2D-1.2B method (e2d/e2d12b/pipeline.py, docs/MODEL_CARD.md). Per-task
tables in docs/MODEL_CARD.md; raw lines in .auto/results/full_*.json. New light baseline for later rounds: KnOTS
0.7356 +- 0.0102 (926dd061); full-protocol baseline: 69.63 / 69.83.
Lesson: light-benchmark rankings with 150-step branches did not predict the full-budget ranking (KnOTS +0.006 light,
+1.0/+1.6 full; Gram +0.010 light, +0.1/-0.0 full). Rounds that change the merge rule should now be screened on
full-budget branches (SRC=e2d12b-xfull,e2d12b-xfull-k) rather than e2d12b-x.
Full-branch light screening (Dec 19 11:10): measure.sh accepts SRC=e2d12b-xfull,e2d12b-xfull-k. Baselines pushed:
KnOTS pipeline (be5d70ba) and TA (.auto/candidates/00_ta.py, d0939b7b) on the full-budget branches. Rounds R15+
compare against KnOTS on these branches with the same 2 x std rule.
Light baselines on full-budget branches (Dec 19 12:45): KnOTS 0.8167 +- 0.0100 (boolq .843 arc .883 wg .723);
TA 0.7989 +- 0.0084 (boolq .820 arc .877 wg .700). The light gap (+0.018) matches the full-protocol gap. Keep bar for
R15+: score > 0.8367.
- R15 KnOTS with activation-aware (Wanda-style) TIES trimming, bf71e7bc: pushed 12:50.
- Ablations (not rounds, explain the KnOTS gain): TA lam 1.0 (abl_ta1, c9ee5a12) = is it only the effective scale of
  TIES' disjoint mean?; TIES without the KnOTS basis (abl_ties, 2d29de2f) = does the shared SVD basis matter? Pushed 12:50.
Results (Dec 19 14:45, light on full-budget branches):
- R15 activation-aware KnOTS trimming 0.8133 +- 0.0120 (boolq .833 arc .880 wg .727): discard (= KnOTS; the base
  model's input statistics do not change which aligned coefficients matter).
- Ablation TA lam 1.0: 0.7844 +- 0.0184 (boolq .833 arc .853 wg .667), below TA lam 0.5 (0.7989): the KnOTS gain is
  not a scale effect.
- Ablation TIES without the KnOTS basis: 0.8100 +- 0.0208 (boolq .813 arc .877 wg .740): most of the gain over TA
  (+0.011 of +0.018) comes from TIES itself (trim, sign election, disjoint mean); the shared SVD basis adds +0.007,
  within noise. A full-protocol run of plain TIES would settle whether the basis matters.
Headroom check (pushed 14:55): oracle_reading / oracle_knowledge / oracle_common on the full-budget branches
(SRC=e2d12b-xfull,e2d12b-xfull-k). If the per-task oracle clearly beats KnOTS on its own task, the next step is
verified multi-teacher distillation into the KnOTS model (GPU queue #3 reworked); if not, merging has reached the
branches' ceiling and the lever is the branches (OSRM init, more data).
Headroom result (Dec 19 16:35, light, full-budget branches; each branch alone at lam 1):
| task | own branch alone | KnOTS | gap |
|---|---|---|---|
| boolq (reading) | .873 | .843 | +3.0 |
| arc_easy (knowledge) | .880 | .883 | -0.3 (merge transfers positively) |
| winogrande (common) | .740 | .723 | +1.7 |
| mean | .831 | .8167 | +1.4 |
Overall single-branch scores: reading 0.7800 +- 0.0033, knowledge 0.7411 +- 0.0184, common 0.7767 +- 0.0233.
Conclusion: KnOTS already recovers all but 1.4 points of the per-task ceiling; the ceiling (0.831) is below the keep
bar (0.8367), so no merge rule or distillation into the merge can pass it on these branches. Remaining levers are
branch-side (stronger branches, especially knowledge: train acc 0.755, its ARC accuracy equals the merge's).
SESSION 2 PAUSED after R15 (5 of 10 rounds): no candidate left with an estimated keep chance >= 0.5; GPU options
queued in .auto/gpu_queue.md for the user's decision.

## Session 2, resumed Dec 20 (user approved GPU queue #4, #5, #6 and the Depth-MOPD idea)
Rounds planned: R16 verified multi-teacher distillation into KnOTS (output only), R17 Depth-MOPD (outputs + hidden
states at layers 4/8/12), R18 OSRM-initialised branches + KnOTS, R19 stronger knowledge branch (3000 steps) + KnOTS.
All light-measured on full-budget branches against KnOTS 0.8167 +- 0.0100 (keep bar 0.8367); a light winner or a
consistent gain gets a full CPU eval. Fetch commands:
  R16: cp .auto/candidates/16_vmtd_out.py e2d/e2d12b/pipeline.py; SRC=e2d12b-xfull,e2d12b-xfull-k,e2d12b-dist bash .auto/measure.sh
  R17: same with 17_depth_mopd.py
  R18: SRC=e2d12b-xosrm bash .auto/measure.sh (pipeline unchanged = KnOTS)
  R19: SRC=e2d12b-xfull,e2d12b-xk3k bash .auto/measure.sh (xfull has no knowledge adapter; xk3k supplies it)
Results Dec 20 07:30:
- R19 stronger knowledge branch (3000 steps) + KnOTS 0.8100 +- 0.0145 (boolq .823 arc .890 wg .717): discard. ARC up,
  BoolQ down: the longer-trained branch drifts further from the base and interferes more with reading.
- R18 OSRM-initialised branches: crash (loss NaN in all three branches by step 1500; onset unknown because only the log
  tail is readable). Needs a short GPU debug run (log every 10 steps, fp32 LoRA forward) before any retry.
- R16 / R17 (distillation, Depth-MOPD): light measures running.
- R16 verified multi-teacher distillation (output) 0.8111 +- 0.0158 (boolq .833 arc .883 wg .717): discard.
- R17 Depth-MOPD (output + hidden states at layers 4/8/12) 0.8200 +- 0.0186 (boolq .853 arc .890 wg .717): discard
  (+0.003 over KnOTS, +0.009 over output-only; within noise, below the 1-std bar for a full eval).

## SESSION 2 FINAL SUMMARY (Dec 20; R11-R19 run, R20 not run: no idea left with a clear expected gain)
Light benchmark (BoolQ / ARC-Easy / WinoGrande validation, 3 seeds x 100 items). R11-R13 on 150-step branches
(TA 0.7300), R15-R19 on full-budget branches (KnOTS 0.8167, TA 0.7989).
| Round | Idea | Score | Status |
|---|---|---|---|
| R11 | E2D-Gram (RegMean anchored to TA) | 0.7400 +- 0.0067 | discard (full protocol = TA) |
| R12 | LoRI-D branches (frozen A) | 0.7222 +- 0.0164 | discard |
| R13 | learned layer coefficients (AdaMerging) | 0.7389 +- 0.0135 | discard (full protocol < TA) |
| R14 | KnOTS-TIES (full-budget evidence) | full 69.63 / 69.83 vs TA 68.60 / 68.20 | KEEP: the E2D-1.2B method |
| R15 | KnOTS + activation-aware trimming | 0.8133 +- 0.0120 | discard |
| R16 | verified multi-teacher distillation | 0.8111 +- 0.0158 | discard |
| R17 | Depth-MOPD distillation | 0.8200 +- 0.0186 | discard (best light, within noise) |
| R18 | OSRM-initialised branches | NaN | crash |
| R19 | stronger knowledge branch (3000 steps) | 0.8100 +- 0.0145 | discard |
What we learned:
1. Light rankings on weak (150-step) branches did not predict full-budget rankings; screen on full-budget branches.
2. KnOTS-TIES beats task arithmetic by +1.0 / +1.6 mean points (full protocol); the ablations put most of the gain on
   TIES sign/trim conflict resolution, not on scale.
3. KnOTS recovers all but 1.4 light points of the per-task single-branch ceiling (0.831); that ceiling is below the
   2-std keep bar, so further merge or distillation rounds cannot pass the bar with these branches.
4. Distilling intermediate layers (Depth-MOPD) beats output-only distillation at equal steps (+0.009, BoolQ +2.0),
   in line with arXiv 2612.28238, but neither clears KnOTS beyond noise at 600 steps.
5. Making one branch stronger (knowledge, 3000 steps) raises its task and costs another (BoolQ): interference grows.
GPU used this week: ~6.5 h of 12.

## Session 3 (Dec 21; user-directed: Depth-MOPD at 2000 steps + multi-task LoRA control)
- R20 = Depth-MOPD 2000 steps, 7 layers (20_depth_mopd_d7). Ablation: 3 layers (20b_depth_mopd_d3). Light measure:
  cp candidate; SRC=e2d12b-xfull,e2d12b-xfull-k,e2d12b-dist2k bash .auto/measure.sh. Beats KnOTS by >= 1 std ->
  full CPU eval (kind full, same SRC), compared with KnOTS full 69.63 / 69.83.
- Control (not a round): one multi-task LoRA on all three groups with balanced sampling, 4500 steps (= 3 x 1500):
  ctl_mtl64 / ctl_mtl192 with SRC=e2d12b-mtl, light AND full protocol (kind full) for the paper table.
Results Dec 21 06:55:
- Ablation Depth-MOPD 2000 steps, 3 layers (4/8/12): 0.8267 +- 0.0265 (boolq .863 arc .883 wg .733). +0.010 over
  KnOTS, exactly where the per-task headroom was (BoolQ +2.0, WG +1.0); 600 -> 2000 steps: 0.8200 -> 0.8267. Full
  protocol pushed (e2d12b-f-dmopd2kd3full) because the light std is large.
- R20 (7 layers, 2000 steps): light measure still running.
- Multi-task LoRA control trained: r64 train acc 0.815, r192 0.833 (4500 steps). Full protocol pushed (mtl64full,
  mtl192full); light mtl64 pushed (f4072304); light mtl192 waits for a CPU slot.
Results Dec 21 08:35:
- R20 Depth-MOPD 2000 steps, 7 layers: 0.8233 +- 0.0240 (boolq .863 arc .883 wg .723); below the 3-layer variant
  (0.8267): more distilled layers do not help at this budget. No full eval (below d3).
- CONTROL multi-task LoRA r64 (one adapter, balanced groups, 4500 steps): light 0.8222 +- 0.0019 (boolq .843 arc .890
  wg .733), above KnOTS (0.8167) on light, with a very small seed std. If the full protocol confirms it, plain joint
  training at equal compute matches or beats composing separately trained branches on in-distribution tasks; E2D's case
  then rests on what joint training cannot do (independent/asynchronous training, adding a branch without retraining,
  privacy of branch data), not on accuracy at equal compute.
- CONTROL multi-task LoRA r192: light 0.8122 +- 0.0201 (boolq .863 arc .850 wg .723), below r64 (0.8222) and KnOTS
  (0.8167): the larger joint adapter fits BoolQ better but loses ARC.

### Session 3 full-protocol results (Dec 21 16:20; acc %, 500 items per task per split)
| Model | visible mean | hidden mean | both |
|---|---|---|---|
| LFM2-1.2B base | 58.20 | 57.90 | 58.05 |
| E2D task arithmetic | 68.60 | 68.20 | 68.40 |
| E2D KnOTS-TIES | 69.63 | 69.83 | 69.73 |
| E2D KnOTS-TIES + Depth-MOPD (3 layers, 2000 steps) | 71.87 | 70.93 | 71.40 |
| Control multi-task LoRA r64 (4500 steps) | 71.87 | 70.57 | 71.22 |
| Control multi-task LoRA r192 | 70.53 | 68.80 | 69.67 |
KEEP: KnOTS-TIES + Depth-MOPD becomes the E2D-1.2B method (+2.24 / +1.10 over KnOTS on both splits); pipeline.py =
.auto/candidates/20b_depth_mopd_d3.py (light 0.8267, hash dc06ec96 with SRC dist2k). Per-task tables in
docs/MODEL_CARD.md.
Control verdict: E2D-1.2B ties joint multi-task training (r64) and uses more compute (2000 distillation steps); weight
merging alone is below joint training. E2D does not win on accuracy at equal compute; its case is modularity
(independent branches, add/replace a branch without retraining) at equal accuracy.
SESSION 3 CLOSED. GPU week total ~10.7 h of 12.

## Held-out evaluation (Dec 21 17:00; user: "đo trên các task held-out trước")
Tasks none of the branches trained on: CommonsenseQA (val), SocialIQA (val, lighteval/siqa mirror), QASC (val), PIQA
(val, baber/piqa mirror); RACE (test) is only near-held-out (RACE train is inside MMLU auxiliary_train, used by the
knowledge branch). 500 items each (items 0-499), zero-shot log-likelihood, acc and acc_norm.
Kernels (CPU, kind full/fullbase, --tasks race,csqa,siqa,qasc,piqa --splits visible):
e2d12b-f-ho-e2d (E2D-1.2B: KnOTS + Depth-MOPD), e2d12b-f-ho-knots (KnOTS only), e2d12b-f-ho-mtl64 (multi-task
control), e2d12b-f-ho-lfm2 (LFM2-1.2B base) pushed; e2d12b-f-ho-qwen15 (Qwen2.5-1.5B) waits for a CPU slot
(push: cd .auto/kernels/e2d12b-f-ho-qwen15 && kaggle kernels push -p .). Next frontier rows after that: LFM2.5-1.2B-Base,
Qwen3.5-0.8B-Base, OLMo-2-0425-1B (fullbase --base <id>).
Held-out results (Dec 22 00:15): ho-e2d, ho-knots, ho-mtl64, ho-lfm2 complete -> docs/HELDOUT.md. ho-qwen15,
ho-lfm25 (LiquidAI/LFM2.5-1.2B-Base), ho-qwen35 (Qwen/Qwen3.5-0.8B-Base), ho-olmo (allenai/OLMo-2-0425-1B) pushed
Dec 22 00:15 (successfully pushed).

## Generation evaluation (Dec 22; user: "đo sinh văn bản và IFEval tiếp theo")
scripts/gpu/gen_eval.py: IFEval (all 541 prompts, lm-eval's official scorer; prompt/instruction level, strict/loose)
and GSM8K (first 200 test problems, zero-shot CoT, exact match), greedy decoding with each model's chat template,
CPU batch 1. Kernels (kind full/fullbase, --script gen_eval.py --limit 541 --tasks ifeval,gsm8k --splits visible):
pushed: e2d12b-f-gen-lfm2 (LFM2-1.2B, E2D's base; an instruction-tuned model).
waiting for CPU slots (push with: cd .auto/kernels/e2d12b-f-<h> && kaggle kernels push -p .), in this order:
gen-e2d (E2D-1.2B), gen-mtl64 (multi-task control), gen-knots (KnOTS only), gen-lfm25i (LiquidAI/LFM2.5-1.2B-Instruct),
gen-qwen15i (Qwen/Qwen2.5-1.5B-Instruct).
Key question: do the multiple-choice LoRA branches (and the merge) damage LFM2-1.2B's instruction following?

## Frontier reference models up to 30B (Dec 22; user: "thêm vài SLM frontier mới nhất ... dưới 30B")
Chosen as the strongest open, non-gated model per size class (not to flatter E2D): each is evaluated on the 6
in-distribution tasks (visible split, items 0-499, MMLU 500 random) AND the 5 held-out tasks, scripts/gpu/evaluate.py.
- e2d12b-ref-m (GPU, pushed Dec 22 ~03:00): Qwen3-1.7B-Base, SmolLM3-3B-Base, Qwen3.5-4B-Base (GPU0); Qwen3.5-2B-Base,
  Phi-4-mini-instruct, gemma-4-E2B (GPU1). ~1 GPU h.
- e2d12b-ref-l (prepared; push after the Kaggle weekly GPU reset, Sat Dec 26): Qwen3.5-9B-Base, Olmo-3-1025-7B,
  LFM2.5-8B-A1B-Base, gemma-4-E4B (fp16 sharded over 2 T4).
- e2d12b-ref-xl (prepared; after the reset): Qwen3.6-27B, gemma-4-26B-A4B (NF4 4-bit over 2 T4).
Results: RESJSON <org__model> lines in each kernel log -> .auto/results/ref_<org__model>.json. Tables: 6-task rows go
into docs/COMPARISON.md (acc_norm for ARC-C and HellaSwag, as in that table), held-out rows into docs/HELDOUT.md; add a
params column and sort by params. Note: param counts of 4-bit models come from the HF model card (packed weights).

## Exclusive knowledge and synthetic deduction (Dec 22; user via another session)
Papers checked against their abstracts (huggingface.co/api/papers): 2612.30467 (MergeWorld: equal averaging keeps
29-47% of branch-exclusive facts; merged Llama-3-8B loses 33-49% of parent-exclusive items; Allocation Law: splitting
per-fact exposure equally across branches lifts retention 23-29% -> 69-98%, OLMo-2-1B +28-32 pp; post-hoc TIES does not
rescue) and 2612.04365 (5-40% program-written deduction in SFT: Qwen2.5-7B ProofWriter depth-3 up to +15, above 14B/32B
on the same corpus; FOLIO +6.4, BBH multi-step +6.7, GPQA +4.4). The newsletter summaries were accurate.
1) Audit: scripts/gpu/exclusive_audit.py, kernel e2d12b-audit (CPU, pushed Dec 22 ~03:40): per-item ΔNLL on 150 seen
   training items per branch; exclusive set = learned by its branch only; retention of base, branches, TA, KnOTS,
   KnOTS+Depth-MOPD (merge vs distill), multi-task r64. Result line "AUDIT {...}" in the log.
2) Allocation: task_sft --alloc_self 0.5 (own group 50%, others 25% each, same 1500 steps). GPU kernel e2d12b-xalloc
   prepared (after the GPU reset). Then KnOTS on SRC=e2d12b-xalloc: light (keep bar vs KnOTS 0.8167), full protocol,
   and the audit (exclusive retention vs the specialised branches).
3) Deduction (modular 4th branch): e2d/deduction.py generator, group "deduction"; GPU kernel e2d12b-xded prepared
   (after the reset). Candidate .auto/candidates/23_knots4_deduction.py (KnOTS over 4 branches, old 3 not retrained).
   Eval tasks proofwriter (tasksource/proofwriter OWA depth-3, True/False/Unknown) and dedgen (held-out vocabulary,
   depth 6-8). Baseline kernels prepared, waiting for CPU slots: e2d12b-f-pw-lfm2, pw-e2d, pw-knots, pw-mtl64
   (--tasks proofwriter,dedgen). After xded: pw-knots4 (23 candidate, SRC e2d12b-xfull,e2d12b-xfull-k,e2d12b-xded,
   tasks 6 main + proofwriter,dedgen, visible) to check the deduction gain and that the 6 tasks hold.
Dec 22 06:50: ref-m results saved (6 models, no errors) -> docs/HELDOUT.md "Frontier reference models". ho-lfm25 and
ho-qwen35 complete (saved); ho-qwen15, ho-olmo, audit still running. gen-lfm2 v1 FAILED (lm_eval install downgraded
huggingface-hub to 1.33, transformers 5 refused to import); fixed (pip --no-deps lm_eval==0.4.13 + scorer deps), all gen
kernels regenerated, gen-lfm2 v2 pushed; gen-e2d waits for a CPU slot.
Dec 22 09:00: ho-qwen15 and ho-olmo complete (logs not fetched: Kaggle 429 rate limit); gen-e2d and pw-lfm2 pushed.
Fetch results with scripts/kaggle/fetch_results.py (waits on 429), e.g.
  python3 scripts/kaggle/fetch_results.py e2d12b-f-ho-qwen15=.auto/results/full_ho-qwen15.json:split e2d12b-f-ho-olmo=.auto/results/full_ho-olmo.json:split e2d12b-audit=.auto/results/audit_full.json:audit e2d12b-f-gen-lfm2=.auto/results/gen_gen-lfm2.json:gen
Dec 22 11:40: audit, ho-qwen15, ho-olmo, pw-lfm2 collected (docs/EXCLUSIVE.md written; HELDOUT rows added). ProofWriter
baseline LFM2-1.2B: proofwriter 39.0, dedgen 37.4 (3-way, chance 33.3). pw-e2d and pw-knots pushed; pw-mtl64 waits.
Dec 23 02:45: gen-lfm2, gen-e2d, pw-e2d, pw-knots collected -> docs/GENERATION.md, docs/DEDUCTION.md. Pushed pw-mtl64,
gen-mtl64, gen-knots; gen-lfm25i and gen-qwen15i wait for CPU slots.

## Dec 23: model card on Hugging Face, MMLU-Pro (user: "đẩy model card lên Hugging Face ... đo MMLU-Pro ... unslop")
- https://huggingface.co/KenyaWashed/E2D-1.2B (public, card only, no weights): README.md = docs/MODEL_CARD.md with
  repo paths turned into GitHub links (commit c96fa905 on HF). Update it with mcp Hugging_Face hf_fs_write put when the
  card changes.
- MMLU-Pro task in evaluate.py (TIGER-Lab/MMLU-Pro test, 10 options, zero-shot letter log-likelihood, 1000 random items
  seed 0; not comparable to the 5-shot CoT leaderboard). CPU kernels prepared, waiting for slots: e2d12b-f-mp-e2d,
  mp-lfm2, mp-mtl64, mp-knots. GPU (after the reset): e2d12b-ref-mp (10 reference models <=5B, MMLU-Pro only),
  mmlu_pro also added to e2d12b-ref-l and e2d12b-ref-xl.
Dec 23 03:40: GPU had room, so MMLU-Pro runs on GPU now: e2d12b-ref-mp (10 reference models) and e2d12b-f-mp-e2d (E2D-1.2B,
kernel switched to enable_gpu). mp-lfm2, mp-mtl64, mp-knots stay in the CPU queue. GPU this week ~11.7 + ~0.5 h.

## GPU policy change (Dec 23, user: "cho chạy hết 30 tiếng luôn á, ko đặt trần")
No self-imposed weekly cap any more: use GPU up to the Kaggle account limit (30 h/week, shared with the user's other
sessions; a push refused for quota means wait for the reset). Do not wait for Sat Dec 26: push GPU kernels as soon as
one of the 2 GPU slots is free, in this order: e2d12b-xded, e2d12b-xalloc, e2d12b-ref-l, e2d12b-ref-xl; then move the
slow CPU-queued evals to GPU (set "enable_gpu": true in their kernel-metadata.json before pushing): gen-lfm25i,
gen-qwen15i, gen-mtl64/gen-knots if still not done, mp-lfm2, mp-mtl64, mp-knots.
Dec 23 04:25: ref-mp collected (refmp_*.json; gemma-4-E2B OOM, re-run queued as e2d12b-ref-mp2 with --bs 2; OLMo-2-1B
scores 10.5 = chance on 10 options); pw-mtl64 collected (ProofWriter 64.6, dedgen 46.0); xded pushed on GPU.
ref-l / ref-xl regenerated with per-model --bs; their MMLU-Pro uses the first 500 of the same seed-0 sample (the E2D
family and ref-mp use 1000). GPU queue after xded and mp-e2d: xalloc, ref-l, ref-xl, ref-mp2, then CPU evals moved to GPU.
Dec 23 04:45 (user: "chạy cái mmlu pro trước"): MMLU-Pro first. mp-lfm2 and mp-knots pushed on CPU; mp-mtl64 switched to
GPU and goes in the next free GPU slot, then ref-mp2 (gemma-4-E2B), then xalloc, ref-l, ref-xl.

# Session 4: E2D in its original spirit (Dec 23; user: "quay lại tinh thần ensembles to dense")
Objective: compose several TINY pretrained models into ONE wider dense model (exact width merge, then healing) that
competes with a dense model of the same size. E2D-1.2B (branches on one base, merged) stays as the merging result; this
session is the Ensemble-to-Dense result.
- Members: Qwen/Qwen2.5-0.5B, Qwen2.5-0.5B-Instruct, Qwen2.5-Coder-0.5B (identical shapes: D 896, 24 layers, 14 heads,
  2 KV heads, 151936 vocab). Exact merge = one model of width 2688 whose logits equal the members' mean at init.
- Target dense model: Qwen/Qwen2.5-1.5B (1.54B), same family. Its ten-task score on this protocol is 59.98
  (docs/COMPARISON.md six tasks + docs/HELDOUT.md four held-out tasks).
- Metric (higher is better): mean % over ten zero-shot tasks, 500 items each: ARC-C acc_norm, ARC-E, WinoGrande, BoolQ,
  MMLU (500 random), HellaSwag acc_norm, CSQA, SIQA, QASC, PIQA. std = standard error of that mean (about 0.7).
  Keep rule: score - best > 2 x max(std, best std).
- Command: bash .auto/measure_true.sh (Kaggle GPU kernel e2d12b-t-<hash>: e2d/e2dtrue/run.py runs heal_hf.py when the
  recipe asks for healing, then evaluate.py; result cached in .auto/results/true_<hash>.json).
- Files in scope: e2d/e2dtrue/recipe.py (the candidate), e2d/hf_merge.py, scripts/gpu/heal_hf.py; new methods go there.
- Constraints: no benchmark training data in healing (generic web text only), so the comparison with dense base models
  is fair; GPU up to Kaggle's 30 h/week; never touch other branches.
Prior evidence (research branch, read-only): the exact Qwen2.5-0.5B + Instruct merge was >= the best member on 4/6
tasks with no training; narrow-domain healing caused forgetting, self-distillation (KL to the ensemble) fixed most of it
but healing did not beat the exact merge; at small scale a compute-optimal single model beats compositions, and E2D's
clear advantage is parallel, communication-free training.
Note (Dec 23 05:15): the tied-head commit changed hf_merge.py / heal_hf.py, so the exact-merge recipe now hashes to a3a39815
instead of 871ade8a. Its result does not depend on that change (tie is off). When e2d12b-t-871ade8a completes, fetch it
once (python3 scripts/kaggle/fetch_results.py is not enough: write .auto/results/true_a3a39815.json with score/std/time_s from
its RESULT line, e.g. by temporarily running measure_true.sh logic on slug e2d12b-t-871ade8a) and do NOT push a3a39815.
Single-member reference: recompute its hash with the current files before pushing.
Session 4 progress (Dec 23 06:45): baseline exact merge K=3 = 51.78 +- 0.68 (run 23, keep; dense Qwen2.5-1.5B 59.98).
Round 1 pushed: cross r64 + self-distillation, 1500 steps, bs 2 x accum 8, T 512 (hash fa3ccd85, kernel e2d12b-t-fa3ccd85).
Single-member reference Qwen2.5-0.5B pushed (hash 22fba795; recipe edit MEMBERS=["Qwen/Qwen2.5-0.5B"], steps 0).
MMLU-Pro E2D-1.2B 30.2 (docs/MMLU_PRO.md). xded done (deduction branch, train acc 0.968); pw-knots4 eval generated,
waiting for a CPU slot (push .auto/kernels/e2d12b-f-pw-knots4). Deep research on growth/composition/fusion running ->
reports/Ghép mô hình nhỏ thành lớn.md; use its recommendations for the next rounds.
Dec 23 07:20: healing tools committed (heal_hf --target minCE, --distill_decay, --layers; hf_merge star pattern and
layer subset; recipe keys target, distill_decay, layers). Aliases: round-1 recipe now hashes to 118db70a (alias of fa3ccd85),
single-member recipe to 7d7a4f5f (alias of 22fba795); markers in .auto/kernels/e2d12b-t-<hash>/.alias_of_<old>.
Dec 23 07:40: deep-research report done: reports/Ghép mô hình nhỏ thành lớn.md (plan table, section "Kế hoạch thí nghiệm").
Prepared recipe files (copy over e2d/e2dtrue/recipe.py, run bash .auto/measure_true.sh, then git checkout the file
unless it is the round's committed candidate):
- references, not rounds (plan item 0): true_ref_instruct, true_ref_coder, true_ref_qwen2 (single members);
- rounds: true_merge_tie (exact K=3, tied, 1.48B), true_merge_qwen2 (Coder replaced by independently pretrained
  Qwen2-0.5B: same shape, same BPE model and token ids as Qwen2.5, only extra special tokens differ), true_merge_k4,
  true_r2_mince (minCE + decay healing), true_r3_star_tie (star, 4 layers, minCE, tied).
Order once round 1 is logged: exact-merge variants first (cheap, ~0.3 GPU h): true_merge_tie, true_merge_qwen2,
true_merge_k4 + the three single references; then healing on the best member set: true_r2_mince, true_r3_star_tie.
Gap-closure ratio to report: (score - best single member) / (59.98 - best single member).
Dec 23 10:00: candidates live in .auto/candidates/true_*.py (round 1 = true_r1_cross.py). To fetch any result:
cp .auto/candidates/<name>.py e2d/e2dtrue/recipe.py; bash .auto/measure_true.sh; git checkout e2d/e2dtrue/recipe.py.
To keep a round: copy its candidate over e2d/e2dtrue/recipe.py, commit, log keep. Pushed now: true_merge_tie (GPU).
Kaggle API 429 is severe (account-wide); single-member reference result not fetched yet.
Dec 23 12:30: Kaggle's kernel-output (log) endpoint answers 429 for hours (status calls still work), so results cannot
be fetched; round 1 still running at 12:30 (heal budget 7 h). Fetch retries cut to 4 per call so a tick does not
hammer the API; just try again next tick. A 60-minute background limit killed one fetch mid-way: always git checkout
e2d/e2dtrue/recipe.py if a temporary copy is left behind.
Dec 23 16:45: true_merge_qwen2 = 51.80 (discard; Qwen2-0.5B helps HellaSwag/QASC/BoolQ, hurts ARC-E/PIQA). Round 1 still
running after ~10 h (1500 steps with teacher + student passes on a 1.9B model exceed the 7 h heal budget, and the
connector model evaluates slowly), so it may hit Kaggle's 12 h session limit. Healing candidates cut to 800 steps,
4 h budget. A duplicate single-member reference kernel was pushed by mistake (e2d12b-t-8cd4b744, same model): its
result is the single-member reference.
Dec 24 02:50: reference single member Qwen2.5-0.5B (kernel e2d12b-t-8cd4b744) = 51.36 +- 0.68 (165 s). Exact K=3 tied
merge 51.72: +0.36 over Base (not significant); gap closure vs Base (51.72-51.36)/(59.98-51.36) = 4%. Instruct/Coder
references still needed (true_ref_instruct, true_ref_coder) to know the best single member.
Round 1 (e2d12b-t-fa3ccd85) was CANCELLED by Kaggle at 12 h with no output: the kernel piped everything through
tail -n 40, so nothing was printed. Likely cause: datasets streaming of FineWeb-Edu hung (pip upgrades huggingface-hub
to 2.8, which datasets 4.8.5 does not support), and a blocked next(it) never reaches the per-step time check.
Fixes (heal_hf.py, run.py, kernel generator): FineWeb-Edu read from one parquet shard with pyarrow (no datasets
streaming); watchdog thread exits 15 min past the budget; checkpoint saved at init and every 100 steps, so evaluation
still runs on the last checkpoint; logs stream line by line (no tail).
Dec 24 03:00: pushed with the fixed healing code: true_r2_mince = e2d12b-t-95133e6d, true_r3_star_tie = e2d12b-t-4736b07e
(both GPU, 800 steps, 4 h budget). Logs now stream: an early fetch shows "step 1/10/50 ... (Ns)" timings; if no step
line appears within ~45 min of start, the data path is still stuck. Next GPU pushes: true_merge_k4, true_ref_instruct,
true_ref_coder, true_ref_qwen2.
Dec 24 03:20: new side track "Merge or MOPD at 2B" in .auto/ideas.md (last section). MOPD-Bench teachers are released
(mopdEvaluation/Qwen3.5-2B-GRPO-*). Order: M0 reference evals, then M1 merges (TA, TIES, KnOTS; GTA only after its
abstract is verified), then M2 ALFWorld. Uses GPU only when a slot is free of Session 4 work; never stop Session 4
kernels for it.
Dec 24 04:10: true_r2_mince (95133e6d) and true_r3_star_tie (4736b07e) both OOM'd at healing step 1 (T4 16 GB; fp32
151936-vocab tensors at bs=2 x T=512 plus MinCE per-member log-probs); evaluation then scored the init checkpoint
(= exact merge) -> logged as crash #27/#28. Weekly Kaggle GPU quota (30 h) is EXHAUSTED (round 1's 12 h hang).
Until the weekly reset, only CPU sessions: E2D_CPU=1 bash .auto/measure_true.sh pushes a CPU kernel. Pushed on CPU:
true_merge_k4 = e2d12b-t-98a022d2, true_ref_instruct = e2d12b-t-ab146b97, true_ref_coder = e2d12b-t-ceb2a474.
TODO before any new healing push: bs=1 accum=16, MinCE teacher in token chunks, run.py must abort when zero healing
steps finished (do not score the init checkpoint), and check why the star+layers checkpoint reports 3.29B params
(cross all-layers reports 1.65B = 1.48B + 0.16B connectors, as expected).
Dec 24 06:25: healing fixes committed: (1) add_connectors with a layer subset now gives the layers without connectors
r=0 CrossLinears (diagonal blocks only); before, those layers kept the DENSE block-diagonal matrices with zero blocks
(K x memory and compute; the 3.29B params of the star run), (2) MinCE teacher in 128-token chunks, (3) checkpoint
records steps_done and run.py stops with HEAL_FAILED (no RESULT line) when no healing step finished, (4) healing
candidates use bs=1, accum=16 (same 8k tokens per step). Tiny-model checks: exact with connectors off (4e-6), 7 of 14
linears carry connectors for layers=[0], MinCE heal runs, steps_done 3 / 0 as expected, checkpoint reloads exactly.
Alias markers added for the pushed CPU kernels (k4 98a022d2, ref_instruct ab146b97, ref_coder ceb2a474).
Dec 24 06:40: measure without touching the tracked recipe: E2D_RECIPE=.auto/candidates/<name>.py [E2D_CPU=1] bash .auto/measure_true.sh (same hash as copying the candidate over recipe.py). Qwen2 reference pushed on CPU: e2d12b-t-7953a370.
Dec 24 11:40: Kaggle status endpoint works again, but the log endpoint (kernel output) still answers 429 for every call since ~05:00; all four CPU kernels (k4, ref_instruct, ref_coder, ref_qwen2) are complete but unread. Retry each tick with 60 s spacing.
Dec 24 13:20: log endpoint still 429 (8 h). Fetch with E2D_TRIES=1 (one call per kernel per tick) so retries do not prolong the throttle; one kernel per tick until a read succeeds.
Dec 24 16:00: single-member references (ten-task mean, same protocol): Instruct 52.62, Base 51.36, Qwen2-0.5B 47.76,
Coder 47.44. BEST SINGLE MEMBER = Qwen2.5-0.5B-Instruct 52.62, ABOVE every exact merge (K=3 51.72-51.80): gap
closure of the K=3 tied merge (51.72-52.62)/(59.98-52.62) = -0.12. Equal-weight logit averaging with members 5 points
weaker (Coder, Qwen2) pulls the mean down (UniTE); CSQA shows it most (Instruct 49.2, merges 44.6-45.2, Base 43.0).
K=4 merge on CPU: killed (RAM, dense fp32 block-diagonal intermediate) -> crash #29.
Consequences: the bar is 52.62, not 51.36. Next: K=2 {Instruct, Base} exact merge (CPU), then validation-fitted
member weights (z = sum_k w_k z_k, w fitted on held-out web text, training-free), and healing with Instruct as hub.
Dec 24 16:30: training-free weighted ensemble: HEAL fit_weights=True grid-searches member logit weights (simplex, step
0.1) on 16k held-out wikitext tokens, then sets them exactly (hf_merge.set_member_weights scales the tied norm slices or
untied head columns by K*w_k; tiny test 5e-6, tied and untied). Not combinable with MinCE healing. Candidates
true_wmerge_k3 (Instruct, Base, Coder) and true_wmerge_k2 (Instruct, Base), pushed on CPU. Alias: k2 29979248 -> new hash.
Dec 25 01:20: true_merge_k2 (Instruct+Base, equal) = 52.48 (discard vs best 51.72 under the 2-sigma rule; -0.14 vs
Instruct alone, gap closure -0.02). true_wmerge_k2 = 51.34: the held-out wikitext fit chose w=[0,1] (Base only) ->
LM loss on web text is the wrong proxy for member weights (it favours the pretraining-objective member; tasks favour
Instruct). true_wmerge_k3 still running (expect the same failure mode). Conclusion for exact ensembles: none beats the
best single member (52.62); only healing (connectors trained with real CE / MinCE) or per-token routing can.
Dec 25 03:35: healing candidates true_r2_mince / true_r3_star_tie now use MEMBERS = [Instruct, Base] (K=2, Instruct first = star hub); push on GPU after the weekly reset. true_wmerge_k3 still running.
Dec 25 06:35: true_wmerge_k3 cancelled at the 12 h CPU limit -> crash #32 (moot, not re-run). No CPU kernels pending; next action: GPU healing pushes after the weekly reset (Sat 00:00 UTC).
Dec 26 00:25: GPU quota back. Pushed on GPU: true_r2_mince = e2d12b-t-477ab804, true_r3_star_tie = e2d12b-t-8b620f8c (K=2 Instruct+Base, MinCE+decay, tied, 800 steps, bs=1 accum=16). Check the streamed log after ~45 min for 'step 1/10/50' timings.
Dec 26 03:50: healing finally runs (8.6-9 s/step on a T4, 800 steps ~2.3 h + eval). K=2 Instruct+Base:
  all-to-all r64 + MinCE + decay: 52.18 (wikitext val 2.721 -> 2.770, worse)   [discard #33]
  star (Instruct hub) at layers 0/6/12/18 + MinCE + decay: 52.58 (val 2.716)  [discard #34]
Sparse star > all-to-all (+0.40 with 1/6 of the params), matching the toy-scale law, but neither beats the best single
member (Instruct 52.62) or the exact K=2 merge (52.48). Diagnosis: FineWeb web-text healing (6.6M tokens) is the wrong
signal for zero-shot reasoning tasks; MinCE on web text prefers Base. Next candidates (GPU): (a) heal on an
instruction/QA-style general mix (no benchmark train splits), (b) per-token learned router over member logits (cheap
control), (c) star at top layers only (16-23), (d) LoRA-on-Instruct control with the same trainable params and tokens.
Dec 26 04:05: pushed GPU true_r4_star_top (star, Instruct hub, layers 16/18/20/22) and true_ctl_lora (LoRA r21 on Instruct alone, ~11.5M params, CE only, same tokens).
Dec 26 17:10: star at top layers 16-22 = 51.36 (discard #35); LoRA r21 control on Instruct alone, same tokens = 51.80
(discard #36). Web-text (FineWeb) training lowers the Instruct model by 0.8: the healing DATA is the bottleneck.
Spread star merge 52.58 vs the equal-training control 51.80: +0.78 (z~0.8, not significant). Top-only links are worse
than spread links (toy-scale "top layers suffice" does not transfer). Next: heal on general instruction data
(chat-formatted, no benchmark train splits) for both the star merge and the LoRA control, same tokens.
Dec 26 17:40: direction B (DLLG member set, all same shape/vocab as Qwen2.5-0.5B): pushed on CPU (GPU slots taken by another session) true_ref_dolphin, true_ref_coderinst, true_merge_dllg (exact K=3 tied; CPU RAM risk like K=4). Direction A (decontaminated instruction-data healing + equal-data LoRA control) per COUNCIL.md section 5 is next on GPU.
