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
