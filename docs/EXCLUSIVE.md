# Exclusive-knowledge audit of E2D-1.2B (after arXiv 2612.30467)

Do the compositions keep what only one branch learned? Items: the first 150 training items of each branch's own data
stream (every one seen by that branch during training). Per item: NLL of the gold option (summed log-likelihood) and
whether the gold option wins. Learned by branch i: NLL_i < NLL_base - 0.5 nats. Exclusive to branch i: learned by i
and not by the other two branches (their NLL > NLL_base - 0.25). Retained by model M: M keeps at least half of
branch i's NLL gain on that item. Accuracy retention: among exclusive items branch i answers correctly, the share M
also answers correctly. scripts/gpu/exclusive_audit.py; raw numbers in .auto/results/audit_full.json.

| Branch | learned / 150 | exclusive |
|---|---|---|
| reading | 147 | 24 |
| knowledge | 96 | 13 |
| common | 103 | 21 |

| Model | Branch | Exclusive retained | Learned retained | Accuracy retained (exclusive) | Mean ΔNLL on exclusive (nats) |
|---|---|---|---|---|---|
| Task arithmetic | reading | 92% | 97% | 87% | +0.50 |
| Task arithmetic | knowledge | 92% | 98% | 92% | +0.46 |
| Task arithmetic | common | 43% | 82% | 85% | +2.03 |
| KnOTS-TIES (weight merge) | reading | 92% | 97% | 91% | +0.41 |
| KnOTS-TIES (weight merge) | knowledge | 77% | 94% | 83% | +0.74 |
| KnOTS-TIES (weight merge) | common | 57% | 78% | 95% | +2.25 |
| KnOTS-TIES + Depth-MOPD (E2D-1.2B) | reading | 100% | 97% | 100% | +0.04 |
| KnOTS-TIES + Depth-MOPD (E2D-1.2B) | knowledge | 92% | 97% | 92% | +0.17 |
| KnOTS-TIES + Depth-MOPD (E2D-1.2B) | common | 81% | 93% | 100% | +1.18 |
| Multi-task LoRA r64 (joint training) | reading | 96% | 99% | 100% | +0.20 |
| Multi-task LoRA r64 (joint training) | knowledge | 92% | 98% | 92% | -0.54 |
| Multi-task LoRA r64 (joint training) | common | 62% | 83% | 100% | +0.57 |

## Findings
1. **Weight merging silently drops exclusive knowledge, on one branch.** The commonsense branch (WinoGrande,
   HellaSwag) keeps only 43% (task arithmetic) and 57% (KnOTS-TIES) of its exclusive items, in the 29-47% range the
   paper reports for equal-weight averaging; the KnOTS merge also drops knowledge-exclusive items (77%). Reading-
   exclusive items survive (92%). Aggregate accuracy hides it: the merges still score 81-94% on these training items.
2. **Distillation restores it.** E2D-1.2B (KnOTS-TIES + Depth-MOPD) keeps 81% of commonsense-exclusive items (from
   57%), 92% of knowledge-exclusive (from 77%) and 100% of reading-exclusive, with 92-100% accuracy retention: the
   verified per-branch teachers put back what the merge filtered out.
3. **Joint training also loses some.** The multi-task LoRA keeps 62% of commonsense-exclusive items (E2D-1.2B 81%),
   92% knowledge, 96% reading; it learns these items more strongly on average (lower ΔNLL) but less uniformly.
Caveat: the exclusive sets are small (13-24 items per branch), so each percentage has an uncertainty of roughly
+-10-20 points; the commonsense contrast (43-57% merge vs 81% distilled) is the clearest signal.
Next: the Allocation Law test (branches trained with 50% own data and 25% of each other group, kernel e2d12b-xalloc)
after the Kaggle GPU reset.
