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

## Added in `new_approach` (2025–2026 arXiv survey: interference, null-space, overtraining, MoE upcycling)
12. **WUDI-Merging** (Cheng et al., 2025, [arXiv:2503.08099](https://arxiv.org/abs/2503.08099)):
    Hypothesis: linear layer task vectors approximate the input subspace, so solving the subspace least-squares objective `min_D sum_i ||(D - tau_i) tau_i^T||_F^2` removes cross-task interference without data or global rescaling.
    Cost: 0 GPU h (CPU test on `e2d12b-x`), ~0.5 GPU h at full budget. Expected gain: +0.5 to +2.0 pts.
13. **Joint Null-Space Projection / NSC** (2026, [arXiv:2603.26317](https://arxiv.org/abs/2603.26317)):
    Hypothesis: projecting each LoRA task vector onto the orthogonal complement of other tasks' dominant right-singular subspaces removes cross-task collisions cleanly as K scales.
    Cost: 0 GPU h (CPU test first). Expected gain: +0.5 to +1.5 pts (larger at K>=4).
14. **OrthoMerge (Orthogonal-Residual Decoupling)** (Yang et al., ICML 2026, [arXiv:2602.05943](https://arxiv.org/abs/2602.05943)):
    Hypothesis: decoupling task updates into tangent (norm-preserving) and radial components preserves the base weights' hyperspherical geometry during merging.
    Cost: 0 GPU h (CPU test first). Expected gain: +0.5 to +1.5 pts.
15. **Checkpoint-Selected Merging / Overtraining Interference** (2025, [arXiv:2506.14126](https://arxiv.org/abs/2506.14126)):
    Hypothesis: long branch fine-tuning memorizes edge cases and increases merge interference (especially on BoolQ); selecting per-branch checkpoints (500/1000/1500 steps) reduces interference.
    Cost: 0 extra GPU h (piggybacks on Order 1 `--save_every 500` + CPU/Order-2 eval). Expected gain: +0.5 to +2.0 pts on BoolQ.
16. **OSRM — Orthogonal Subspace LoRA Training** (Zhang et al., ACL 2025/2026, [arXiv:2505.22934](https://arxiv.org/abs/2505.22934)):
    Hypothesis: freezing mutually orthogonal `lora_A` projections across branches prior to SFT makes task vectors non-interfering by construction.
    Cost: ~2.0 GPU h (proxy K=3/K=6 test). Expected gain: +1.0 to +2.0 pts at higher K.
17. **BTX / LoRA-MoE Upcycling with Router-Only SFT** (Branch-Train-MiX + Router Upcycling / HARC, 2025–2026):
    Hypothesis: keeping experts' `feed_forward` blocks as top-2 MoE experts and training only routers eliminates FFN interference as K scales from 3 to 8.
    Cost: ~0.5–1.0 GPU h per K point. Expected gain: prevents dense merge plateau at K>=4.
