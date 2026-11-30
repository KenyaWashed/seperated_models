# Ensemble-to-Dense: Growing a Large Language Model from Independently Trained Small Models without a Scaffold

[**Paper (PDF)**](paper/main.pdf) · [LaTeX source](paper/) · [Research log](docs/RESEARCH_LOG.md)

> **TL;DR.** Train *K* small GPTs completely independently (e.g. one per free Kaggle session, with no
> communication). Then merge them, **exactly**, into one GPT that is *K×* wider and whose output equals
> their logit ensemble at initialization. A short healing phase learns the zero-initialized
> cross-model connections. At **equal total FLOPs**, the merged model beats a dense model of the same
> size trained from scratch in every setting we tested, and 14–83% of its compute runs on parallel workers.

This work continues the research gap left by
*Mixture of Training* ([Sabry et al., 2026, arXiv:2608.13277](https://arxiv.org/abs/2608.13277)).
MoT trains layer blocks separately inside a **frozen pretrained scaffold** of the target size and then reassembles them.
E2D needs **no scaffold**, and its components co-adapt during healing.

## Method in one picture

```
 worker 1: GPT_d ─┐                                ┌ W1  0   0   0 ┐   group-wise RMSNorm,
 worker 2: GPT_d ─┤   exact merge (block-diag)     │ 0   W2  0   0 │   heads aligned with groups,
 worker 3: GPT_d ─┼──────────────────────────────▶ │ 0   0   W3  0 │   LM head = [U1..UK]/K
 worker K: GPT_d ─┘   = logit ensemble at init     └ 0   0   0   W4┘
                                                     ▲ off-diagonal "connectors" (zero-init) are
                                                       learned during healing
```

## Key results (byte-level LM, CPU-scale, validation bits/byte, lower is better)

| Setting (K=4) | Ensemble | Heal-diag (no connectors) | **E2D** | Dense, same FLOPs |
|---|---|---|---|---|
| T=1.5k, H=600 | 2.246 | 2.020 | **1.923** | 2.104 |
| T=6k, H=600 | 1.855 | 1.736 | **1.704** | 1.819 |
| T=12k, H=600 | 1.776 | 1.667 | **1.643** | 1.664 |
| T=1.5k, H=2.4k | 2.246 | – | **1.680** | 1.726 |
| T=6k, H=2.4k | 1.855 | – | **1.592** | 1.637 |
| width 512 (d=128), T=3k | 1.768 | 1.635 | **1.620** | 1.864 (best LR) |

**Crossover vs. growth from a single model.** Train one small model K× longer (sequentially), duplicate it, and heal it the same way.
This wins when per-worker budgets are small. Once small models saturate, E2D wins even at equal FLOPs, while needing K× less wall-clock time.

<p align="center"><img src="docs/assets/fig_cross.png" width="480"></p>

Negative results, also reported in the paper: low-rank connectors, shared-seed branching, and hierarchical merges do not beat flat full-rank E2D.

## Repository layout

```
e2d/                    # library
  data.py               #   byte-level corpus + (domain-)sharded sampling
  model.py              #   GroupedGPT (group RMSNorm, group-aligned heads)
  merge.py              #   exact E2D merge (flat & hierarchical), low-rank connectors
  train.py              #   training loop, bits/byte evaluation
scripts/
  run_experiment.py     # phase A (parallel workers) + phase B (compose/heal) + baselines
  reproduce_all.sh      # every experiment in the paper, in order
  stages/               # the stage scripts actually run during the research loop
analysis/               # result JSON -> paper tables & figures (no hand-copied numbers)
results/<run>/          # raw results: res.json (all curves), log.txt
logs/                   # stdout of each stage
paper/                  # main.tex, refs.bib, figures/, tables/, Makefile, main.pdf
docs/RESEARCH_LOG.md    # stage-by-stage findings, hypotheses, negative results
tests/test_merge.py     # exactness tests for the merge
```

## Quickstart

```bash
pip install -r requirements.txt
python tests/test_merge.py                                  # merge is exact (err ~1e-7)
python scripts/run_experiment.py --name demo --K 4 --d 64 --T 1500 --H 600 \
       --methods ens,heal_cross,heal_full,heal_diag,dense_flop,grow1
python analysis/make_tables.py && make -C paper
```

Methods (`--methods`): `ens`, `heal_full`, `heal_cross` (experts frozen), `heal_diag` (control:
no connectors), `heal_lr{r}` / `heal_dlr{r}` (low-rank connectors), `hier` / `hierc` (hierarchical
merges), `grow1` (Net2Net-style baseline), `dense_H`, `dense_flop[@lr…]`, `dense_long@x{n}`, `dense_G`.
`heal_*@hlr{lr}` overrides the healing LR.

By default the corpus is the CPython 3.13 standard library, so everything runs offline and
reproducibly. Use `--data_dir/--data_glob` to switch corpora.

## Citation

```bibtex
@misc{e2d2026,
  title  = {Ensemble-to-Dense: Growing a Large Language Model from Independently Trained Small Models without a Scaffold},
  year   = {2026},
  note   = {Preprint, code at this repository}
}
```
