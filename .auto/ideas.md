# Ideas for E2D-1.2B (none repeats docs/RESEARCH_LOG.md)

Already tried in the log (not repeated): task arithmetic grid, TIES, TSV-M, Fisher merging (with base as member),
keep-MLP / partial task arithmetic, magnitude top-k sparse MLP vectors, AdaMerging (two variants), reading soups,
routed task vectors, BTX, longer / full-FT / extra-data experts.

All ideas below are data-free merges or a short distillation, testable on the light benchmark (Kaggle CPU).

1. **DARE** (Yu et al., arXiv 2311.03099, "Language Models are Super Mario").
   Hypothesis: randomly dropping 90% of each task vector's entries and rescaling the rest by 1/(1-p) removes redundant
   updates that collide across branches. CPU test: `merge()` with p = 0.9, lam 0.5.
2. **Model Breadcrumbs** (Davari & Belilovsky, arXiv 2312.06795).
   Hypothesis: masking both the smallest and the largest-magnitude entries of each task vector (per layer) removes noise
   and outliers that hurt the other branches. CPU test: drop bottom 85% and top 1% per matrix.
3. **Consensus / TALL masks** (Wang et al., arXiv 2405.07813).
   Hypothesis: weights that matter to only one branch are "selfish" and interfere; keep an entry of the summed vector
   only where at least two branches consider it important (|tau_i| >= lambda_t * |tau_mtl - tau_i|).
4. **Model Stock** (Jang et al., arXiv 2403.19522).
   Hypothesis: the interpolation ratio between the branch average and the base should follow the angle between the
   branches' task vectors, per layer: t = k cos / (1 + (k-1) cos). Replaces the global lam with a geometric rule.
5. **PCB-merging** (Du et al., arXiv 2410.02396).
   Hypothesis: balancing parameter competition within each branch (softmax of normalised magnitude) and between
   branches (similarity) gives per-entry weights better than one lam.
6. **Iso-C, isotropic merging** (Marczak et al., arXiv 2502.04959).
   Hypothesis: flattening the singular-value spectrum of the summed task matrix per layer stops a few dominant
   directions from one branch drowning the others.
7. **Ensemble distillation into the dense model** (FuseLLM, Wan et al., arXiv 2401.10491; the literal
   ensemble-to-dense step). Hypothesis: after the merge, a short LoRA pass that matches the average next-token
   distribution of the three branches on unlabelled task inputs recovers what averaging lost. CPU test: 40 steps.
8. **Merging Experts into One (MEO)** (He et al., arXiv 2310.09832). Mostly for MoE layers; kept as background for a
   later MoE-to-dense variant, not scheduled.

## Added after rounds 1-7 (all discarded: sparsifying or reweighting entries of low-rank task vectors does not help)
9. **Orthogonality-adjusted task arithmetic** (E2D-1.2B; related: arXiv 2510.03262, 2505.15875). Model Stock showed
   near-zero cosines between branches, so TA's lam = 0.5 halves updates that do not interfere. Per matrix,
   lam_i = 1 / (1 + sum_{j != i} max(0, cos_ij)): orthogonal branches keep their full update, overlap is shared.
   CPU test: candidate 08 (round 8).
10. **KnOTS** (arXiv 2410.19735): shared SVD basis of the concatenated updates, TIES on per-branch coefficients.
    Candidate 09 (round 9).
11. **Output-space (B) calibration** (in the spirit of Pico, arXiv 2604.16826): LoRA interference sits in shared
    directions of B; divide each B direction by the soft number of branches using it, rescale to the TA norm.
    Candidate 10 (round 10; may be combined with round 8 if round 8 is kept).

12. Depth-MOPD ("A Fusion of Minds", arXiv 2612.28238; suggested by the user Dec 20): merge several RL experts into one
    student by distilling intermediate layers as well as outputs; closes ~90% of the base-to-expert gap at 1.5B-7B.
    Both a competitor (fusion by distillation instead of weight merging) and an idea to borrow: here the student is the
    KnOTS merge and the teachers are the branches (round 17, scripts/gpu/distill_merge.py --depth 4,8,12).

## Session 4 ideas (E2D on tiny pretrained models)
- Cross connectors + self-distillation healing on FineWeb-Edu (research-branch v5 recipe), the first healing round.
- Tie the merged embedding and LM head (lm_head = E / K, absorbed into the final per-member norm): exact, cuts ~0.4B
  parameters so the merge matches the dense model's size (~1.48B vs 1.54B).
- Member choice: add Qwen2.5-Coder-0.5B-Instruct (K=4) or swap members; more diverse members raise the ensemble gain.
- Star topology (Instruct as the hub) instead of all-to-all connectors (arrangement research: star wins per parameter).
- Bus connectors (one shared rank-r channel, cost linear in K).
- Unfreeze members at a small learning rate, or LoRA on members plus connectors.
- Depth-MOPD-style healing: per-member hidden-state targets so connectors do not overwrite member features.
- Router-weighted logit combination per token (learned mixture instead of the plain mean head).

## Track: "Merge or MOPD at 2B" (MOPD-Bench teachers; added Dec 24 from the morning brief)
Question: when does training-free merging of domain teachers come close enough to multi-teacher on-policy
distillation (MOPD) that the distillation is not worth its cost? Measured on single-turn AND multi-turn agent tasks.

Checked Dec 24 (HF Papers API and the Hub; arxiv.org is blocked here):
- MOPD-Bench, arXiv 2612.36522 (HF Papers, published Dec 22): 10 methods (standard OPD baselines, single-teacher OPD
  methods applied to MOPD, dedicated MOPD methods), six domains, three model sizes, 14 benchmarks, 450 checkpoint
  evaluations, 12,915 TPU-hours. Findings: basic MOPD with standard OPD objectives already approaches the teacher
  composite reference; similar final scores hide differences in convergence, stability and compute; near-identical
  single-turn scores contrast with sharp divergence and severe degradation on multi-turn agentic tasks.
- Teachers ARE released (org mopdEvaluation, 18 models = 6 domains x 2B/4B/9B): Qwen3.5-{2B,4B,9B}-GRPO-{math, code,
  instruction_following, ALFWorld, WebShop, SearchQA}. Base Qwen/Qwen3.5-2B, architecture
  Qwen3_5ForConditionalGeneration (vision tower included), one 4.57 GB safetensors file per 2B teacher, Apache-2.0.
  Math teacher: GRPO on Rethinking-OPD DAPO Math (17,917 problems), in-domain GSM8K, MATH500, AIME24/25, HMMT25.
  Data and environments: dataset mopdEvaluation/mopd-data (data/raw single-turn sets, data/evalplus, data/alfworld,
  data/webshop, data/searchR1 with the Wikipedia-18 corpus and an E5 Flat FAISS index). Code: github
  aim-uofa/MOPD-Bench (not readable from this session without add_repo; README says it automates download and
  checks). MOPD student checkpoints are not released, so MOPD numbers come from the paper's tables.
- Gated Task Arithmetic, arXiv 2612.30663: NOT verifiable here (not on HF Papers; arxiv.org and Semantic Scholar are
  blocked). Its method details and the model size of its LLM experiments are unconfirmed; implement GTA only after
  reading the abstract (ask the user to paste it, or wait until HF indexes it).

Plan (runs beside Session 4; Session 4 rounds keep GPU priority, never stop its kernels):
M0 (GPU, ~1.5 h): reproduce the reference row with OUR pipeline: Qwen3.5-2B base and each 2B teacher on its own
   single-turn domain (GSM8K + MATH500 for math, HumanEval+/MBPP+ for code, IFEval). If our teacher numbers match the
   paper within ~1-2 points, the paper's MOPD rows are a fair comparison for our merges; if not, compare only within
   our pipeline (merges vs teachers vs base) and say so.
M1 (one GPU kernel per method, ~1-2 h each): merge the six 2B task vectors (teacher - base, language-model weights
   only; vision tower kept from the base) and evaluate in the same kernel (no 4.6 GB model upload): Task Arithmetic
   (lambda tuned on a small dev split, e.g. 0.3/0.5/1.0), TIES (top-20% + sign election), KnOTS-TIES (SVD alignment;
   full-rank GRPO deltas, so per-matrix SVD on GPU), later GTA. Merge tensor by tensor with safetensors safe_open
   (mmap) so RAM stays < 30 GB; the six teachers + base take ~32 GB of the kernel's disk.
   Hypothesis: GRPO task vectors are small and sparse (RL updates), so interference is low and plain TA lands close
   to the teacher composite on single-turn tasks; the open question is multi-turn.
M2 (multi-turn): ALFWorld first (text environment, assets in mopd-data/data/alfworld, CPU env + GPU policy; check
   rollout time of a 2B hybrid-attention model on T4 with a 20-game pilot). WebShop only with the small catalog;
   Search-QA needs the E5 Flat index of Wikipedia-18 (~tens of GB) and is likely out of reach on Kaggle (note it).
   Interesting outcome either way: if merges keep agent skills that MOPD loses (the paper's multi-turn degradation),
   merging is the better consolidation for agents at zero training cost.
Deliverable: table base / six teachers (composite) / TA / TIES / KnOTS / (GTA) / paper MOPD, single-turn and multi-turn,
with GPU-hours for merges vs the paper's TPU-hours for MOPD; docs/MOPD_MERGE.md. Push improvements to GitHub as usual.

## References added Dec 25 (from the morning brief; reference only, no new runs requested)
- "Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training", arXiv 2612.38888 (abstract checked on
  HF Papers; code github.com/tdemin16/Measuring-Factual-Knowledge-Forgetting). Per-fact recall probabilities fluctuate
  across checkpoints; sampling variability alone explains many "forgotten then recovered" facts, so earlier methods
  overstate persistent loss; the paper derives a certified lower bound on knowledge loss in bits.
  Use for E2D: replace the exclusive-knowledge audit's thresholded counts (13-24 items per branch, docs/EXCLUSIVE.md)
  with per-item recall probabilities and the certified bits-lost bound, so "merge drops / distillation restores" is
  measured with error control. Our audit is deterministic log-likelihood (no sampling), so the fluctuation part
  applies less; the bound and per-item probabilities still apply. Prerequisite for any paper built on the audit.
- "Mix Merge" (Ant Group), arXiv 2612.34421: NOT verifiable here (not on HF Papers; arxiv blocked). Brief's summary:
  averaging checkpoints of several pretraining runs with slightly different data mixtures gives +0.61 over 35
  benchmarks for a 124B MoE but only +0.20 for 7.9B, with math lower; checkpoints selected on the same benchmarks.
  Use for E2D: consistent with our small-model results (merging data-varied branches gains little at <=1B: exact
  ensembles of 0.5B members never beat the best member). Treat the numbers as unverified.
