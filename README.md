# seperated_models — Ensemble-to-Dense (E2D) growth

Research code + LaTeX paper (`paper/`) on building a large LM out of small, **independently**
trained LMs (e.g. one per free Kaggle session), continuing the research gap left by
*Mixture of Training* (Sabry et al., 2026, arXiv:2608.13277), which needs a frozen pretrained
scaffold of the target size.

Core idea: K small GPTs of width d are merged into one GPT of width K·d with a
**function-preserving** construction (block-diagonal weights, group RMSNorm, heads aligned
with groups, head = concat/K) so the merged model is *exactly* the logit ensemble at
initialization; a short healing phase then learns the cross-model (off-diagonal) connections.

- `sm/core.py` — data, GroupedGPT, `merge_width`, training loop
- `exp/run.py` — staged experiments (phase A: independent workers; phase B: compose + heal)
- `results/<stage>/res.json|log.txt` — raw results
- `RESEARCH_LOG.md` — stage-by-stage findings and next hypotheses
- `paper/main.tex` — paper written in parallel

Run: `python exp/run.py --name s1 --K 4 --d 64 --T 1500 --H 600` (CPU OK; Kaggle GPU faster).
