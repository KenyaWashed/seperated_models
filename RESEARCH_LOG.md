# Research log — E2D (Ensemble-to-Dense)

Deadline: Sun 2026-11-29 23:59 ICT (16:59 UTC). Scheduled task resumes the loop every 2h.
Gap from MoT (arXiv:2608.13277): needs frozen *pretrained scaffold* of target size; blocks never co-adapt.
Our hypothesis: independently-trained small models can be grown, function-preservingly, into a
wider dense model (exact ensemble at init) and healed cheaply -> beats dense training at equal FLOPs.

## Stage 1 (s1_domain) — K=4, d=64, L=4, T=1500 small steps, H=600 heal steps, domain shards
| method | val bpb |
|---|---|
| small (mean of 4) | 2.562 |
| logit ensemble | 2.246 |
| dense width-256, H steps (equal phase-B wall-clock) | 2.341 |
| dense width-256, equal total FLOPs (975 steps) | 2.104 |
| E2D heal_full | 1.930 |
| E2D heal_cross (experts frozen, only cross blocks) | **1.923** |
Finding: E2D beats equal-FLOP dense by 0.18 bpb; freezing experts loses nothing.
Concerns -> Stage 2: (a) dense lr untuned; (b) is gain from cross-connections or just joint
fine-tuning of experts on all data? (heal_diag control); (c) cheap low-rank connectors;
(d) dense trained much longer (target "big model"); (e) iid vs domain shards; (f) seeds.
