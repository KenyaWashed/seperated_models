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
