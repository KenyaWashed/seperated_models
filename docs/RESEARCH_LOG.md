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

## Stage 2 (same smalls) — controls
| method | bpb |
|---|---|
| heal_diag (joint fine-tune of experts, cross blocks stay 0) | 2.020 |
| heal_lr8 / heal_lr32 (frozen experts + low-rank dense connectors) | 2.081 / 2.018 |
| dense equal-FLOP lr1e-3 / 3e-3 / 6e-3 | 2.139 / 2.104 / 2.325 |
| dense 5H=3000 steps (~3x E2D FLOPs) | **1.696** |
Findings: (1) cross connections give ~0.1 bpb on top of joint fine-tuning -> composition, not just
more training; (2) dense lr already tuned; (3) the "big model" trained 3x longer still wins ->
Stage 3 tests long healing (H=2400, equal FLOPs to dense 3000-ish).

## Stage 3a (s3_long) — long healing H=2400 (same smalls)
| method | total FLOPs (big-step eq.) | bpb |
|---|---|---|
| dense equal-FLOP (2775 steps) | 2775 | 1.726 |
| dense 3000 steps (stage 2) | 3000 | 1.696 |
| E2D heal_cross | 2775 (375 of it on parallel workers) | 1.705 |
| E2D heal_full | 2775 | **1.680** |
Finding: advantage persists at long horizon (-0.046 bpb vs equal-FLOP dense; beats dense with +8% FLOPs).
Full healing overtakes cross-only at long horizon (frozen experts become a bottleneck).
Note: big models show train/val gap (1.46 vs 1.73) -> data-limited regime (10MB corpus).

## Stage 3b — iid shards & seed replication (H=600)
iid: smalls 2.39 (better than domain 2.56), ens 2.207, heal_cross 1.936, heal_full 1.933, heal_diag 2.046.
seed1 (domain): ens 2.244, heal_cross 1.921, heal_diag 2.010, dense_flop 2.125. Orderings replicate.

## Stage 4 — scaling phase A
T=6000 (4x longer small training, still parallel): smalls 2.24, ens 1.855, heal_cross 1.704, heal_full 1.711
  -> total ~2100 dense-step FLOPs (1500 on parallel workers) beats dense 2775-step equal-FLOP (1.726).
K=8, d=32 (merged width 256): smalls ~3.0, ens 2.680, heal_cross **2.031**, heal_diag 2.265, dense_flop(787) 2.211.
  -> connectors worth 0.23 bpb with K=8 (vs 0.10 with K=4).
Next: stage 5 heal_dlr (cheap inference), stage 6 equal-FLOP dense for T=6000 + long heal.

## Stage 5 — cheap-inference connectors (heal_dlr: trainable block-diag experts + rank-r dense connectors)
H=600: dlr8 2.006, dlr32 1.980 (full 1.930, diag 2.020). H=2400: dlr32 1.792 (full 1.680, dense-FLOP 1.726).
Negative: low-rank cross capacity is insufficient; full-rank cross blocks are needed. E2D is thus best
seen as a cheaper/parallel way to *train* a dense model of the merged size.
Next: stage 7 ablation grow1 (Net2Net-like growth from ONE small trained K*T steps) -> is diversity needed?

## Stage 6 — T=6000 long heal: E2D-full 1.592 vs dense equal-FLOP (3900 steps) 1.637. T6000,H600: dense-FLOP(2100) 1.819.

## Stage 7 — KEY ABLATION grow1 (Net2Net-style growth from ONE small trained K*T=6000 steps, all data)
single small (6000 steps) 1.904 (!) ; grow1 merged 1.906 at init -> healed 1.867 (H=600).
vs E2D (4 workers x 1500) 1.923. => at EQUAL FLOPs, single-model growth beats independent experts.
BUT grow1 needs 4x more *sequential* phase-A time. At EQUAL WALL-CLOCK (4 workers x 6000 steps, s4_T6000)
E2D = 1.704 vs grow1(6000) = 1.867. Honest framing: E2D turns *parallel* free compute into quality;
dense/growth wins when compute is sequential. Next (stage 8): Branch-E2D hybrid (shared seed T0 then
K parallel branches) and grow1 at T=24000 (equal FLOPs to s4_T6000).

## Stage 8
Branch-E2D (seed 1500 on all data, then 4 iid branches x1500): smalls 2.14, ens 2.003, cross 1.875, full 1.881, diag 1.918.
  (FLOPs 7500 small-steps, wall 3000) -> branches correlated; not clearly better than grow1 (1.867).
grow1 @ T=6000 scale (single small 24000 steps = 1.750; healed 1.743) vs E2D s4_T6000 cross 1.704.
=> CROSSOVER: at T=1500 growth-from-one wins at equal FLOPs; at T=6000 E2D wins at equal FLOPs AND 4x less
wall-clock. Explanation: small model saturates (capacity-bound) -> extra sequential compute has diminishing
returns, while independent experts add complementary capacity. Stage 9: T=3000 point for the crossover curve.

## Stage 9/10 — crossover curve (K=4, H=600; E2D-cross / grow1 / dense-FLOP)
T=1500: 1.923 / 1.867 / 2.104 ; T=3000: 1.798 / 1.793 / 1.978 ; T=6000: 1.704 / 1.743 / 1.819 ;
T=12000: 1.643 / 1.700 / 1.664. E2D > dense-FLOP everywhere; E2D > grow1 for T>=3000, gap widening.
Single small saturates (1.904 @6k, 1.803 @12k, 1.750 @24k, 1.699 @48k). Healing duplicated copies stops helping.
Domain experts plateau ~2.2 (shard-limited). Dense-FLOP gap narrows at T=12k (fixed H=600) -> future: scale H with T.
Stage 11: hierarchical E2D (pairs -> width128 heal 600, then -> width256 heal 300; same FLOPs as flat H=600).

## Stage 11 — hierarchical E2D (full heal both levels; equal FLOPs to flat H=600, 25% less seq. time)
T1500: pairs 2.068/2.060 -> merged init 1.987 -> spike to 2.221 -> 1.941 (flat full 1.930, cross 1.923)
T6000: pairs 1.823/1.802 -> init 1.728 -> 1.721 (flat cross 1.704). Slightly worse; loss spike after 2nd merge
(full-param healing at lr 1e-3 disrupts trained model). Stage 12: hierc = cross-only at both levels.

## Stage 12 — hierc (cross-only at both levels): T1500 1.955, T6000 1.717 -> not better than hier/flat.
Conclusion: hierarchical E2D = wall-clock/memory trade-off (-25% seq time, pair heal at 1/4 memory) costing 0.01-0.03 bpb.
Stage 13: healing-LR sweep (3e-4 / 1e-3 / 3e-3) for flat heal_cross & heal_full.

## Stage 13 — heal LR sweep: default 1e-3 best or within 0.004 everywhere (cross 1.983/1.923/1.927;
full 1.956/1.930/1.972; T6k cross 1.715/1.704/1.733). Results robust to heal LR.
## Stage 14 — generality: LaTeX .sty corpus (54MB, TeX macro language), K=4, T=6000, H=600 (running)

## Stage 14 — TeX corpus (54MB LaTeX .sty), K=4, T=6000, H=600
smalls 2.17-2.42, ens 1.966, heal_cross **1.827**, heal_full 1.835, heal_diag 1.868, dense-FLOP(2100) 2.010.
=> generalizes to a different language/corpus; gap vs dense even larger (0.18 bpb).
Stage 15: K=2 (d=128) at merged width 256. Stage 16: scale-up K=4, d=128 -> width 512 (~13M params).
TeX grow1: single(24k) 1.860, healed 1.855 -> E2D (1.827) wins at equal FLOPs on TeX too.
Added scripts/kaggle/{train_worker,merge_and_heal}.py (CUDA auto), device-agnostic train/eval.

## Stage 15 — number of pieces at fixed merged width 256 (T=1500, H=600)
K=2 (d=128): smalls 2.12/2.23, ens 1.978, heal_diag 1.868, heal_cross **1.848**, dense-FLOP(1350) 1.974 (gap 0.13).
K=4 (d=64): cross 1.923 vs dense 2.104 (gap 0.18). K=8 (d=32): cross 2.031 vs dense 2.211 (gap 0.18).
=> E2D beats dense for every K; the gap does not shrink with more, smaller pieces, while the parallel share grows.
## Stage 16 — scale-up K=4, d=128 -> width 512 (~13M params), T=3000, H=600
smalls 2.10-2.18, ens 1.768, heal_diag 1.635, heal_cross **1.620**. dense-FLOP @lr3e-3 diverged (2.964) ->
Stage 17 reruns dense @lr1e-3 / 5e-4 and heal_full for a fair comparison.
## Stage 17 — fair dense at width 512: dense-FLOP lr1e-3 1.869, lr5e-4 **1.864**; heal_full 1.623, heal_cross 1.620.
=> E2D beats the best dense by 0.24 bpb at width 512 (vs 0.12-0.18 at width 256): the advantage GROWS with scale.
Stage 18: c2f (cross-then-full) healing on s1_domain / s4_T6000.
## Stage 18 — c2f (cross-then-full, 2nd phase lr/2): T1500 f=.5 1.939, f=.25 1.939 (cross 1.923, full 1.930);
T6000 1.710 (cross 1.704). NEGATIVE: updating the experts' own blocks never helps; connectors-only is best.
Stage 19: grow1 at width 512 (s16_d128) -> does the crossover hold at scale?
## Stage 19 — grow1 at width 512 (T=3000): single d=128 trained 12k steps = **1.553**; duplicated+healed 1.559.
NEGATIVE at this budget: grow-from-one beats E2D (1.620) by 0.07. Wider small models (d=128) are far from
saturation at 12k steps, so the crossover point shifts right (at d=64 it was T~3000). Note the single small model
also beats dense-FLOP width-512 (1.864): at these token-starved budgets the bigger model is compute-bound.
Stage 20: d=128, T=12000 (single 48k steps) -> does E2D overtake grow1 once d=128 saturates?
Stage 20 partial: smalls 2.13-2.24, ens 1.631, heal_cross **1.502** (heal_diag, dense, grow1 running).
Stage 20: heal_diag 1.505 (connectors gain only 0.004 at T=12k, width 512).
Stage 20: dense-FLOP(3600, lr5e-4) 1.562 -> E2D wins by 0.06. grow1 (single 48k steps) running.
## Stage 20 — width 512, T=12k: single d=128 (48k steps) 1.528, grow1 1.517, **E2D 1.502**, dense-FLOP 1.562.
=> CROSSOVER REAPPEARS at width 512: E2D beats grow-from-one at equal FLOPs and 4x less wall-clock, once d=128
experts are trained long enough (T=3k: grow1 wins by 0.07; T=12k: E2D wins by 0.015).
Stage 21: longer healing H=2400 at width 512/T=12k. Stage 22: T=6k midpoint at width 512.

## Stage 23 — head-to-head on standard NLP benchmarks (user request: compete directly with large models)
Network: HuggingFace blocked -> no GPT-2/Pythia checkpoints, no HellaSwag/ARC. Reachable via GitHub mirrors:
PTB (Mikolov splits), WikiText-2 (PyTorch-examples copy, tokenized w/ <unk>), BLiMP (67x1000 minimal pairs) +
the official BLiMP per-paradigm scores of 5-gram / LSTM / Transformer-XL / GPT-2.
Protocol: K=4 workers x d=128 (each sees the full benchmark, own seed) -> width-512 E2D (~13M params),
compared to dense-FLOP (same total compute) and to PUBLISHED larger models (word ppl, BLiMP).
Test bpb with sliding window (stride 64); word ppl = 2^(bits / #tokens incl. <eos>) (PTB test = 82,430 tokens).
Stage 21 (H=2400 at width 512) was cancelled to free the CPU for this.

## Stage 24 — CONNECTION TOPOLOGY (user's direction: how experts are wired is as important as how they are trained)
Prior work trains independently then joins simply (averaging / routing / one fixed merge). Here the wiring itself is
the object of study. Key enabler: with the exact E2D merge, ANY connector subgraph of all-to-all starts from the SAME
function (the ensemble), so topologies are compared at identical init and identical healing budget.
Experts frozen; trainable = connector blocks allowed by adjacency A[i][j] (expert i reads expert j) + norms + head.
Topologies (K=8 directed edges): none 0, chain 7 (pipeline i<-i-1), star 14, ring 16, rand 16 (same #edges as ring,
no structure), hypercube 24, all 56; plus layer placement: all-to-all only in layers 0-1 vs only 2-3.
Next (non-width arrangements): serial/depth stacking of experts, token-level routing between experts (BTX-like).
GPU pipeline (scripts/gpu): FineWeb-Edu + GPT-2 BPE, 4 x (d=192, L=12) -> GPT-2-small-shaped merge; HellaSwag /
LAMBADA / WikiText-103 eval identical for E2D and HF GPT-2; push_to_hub.py. (smoke test in progress)
## Stage 24 results — topology (val bpb; % of the none->all gain; % of all-to-all connector params)
K=8 (d=32, T=1.5k): none 2.452 | chain 2.251 (48%/12%) | star 2.156 (70%/25%) | ring 2.144 (73%/29%) |
  rand-16 2.169 (67%/29%) | hypercube 2.102 (83%/43%) | all 2.032 | all-bottom(L1-2) 2.087 (87%/50%) | all-top(L3-4) 2.134 (76%/50%)
K=4 (d=64, T=6k):  none 1.782 | chain 1.727 (73%/25%) | star 1.717 (87%/50%) | ring 1.718 (85%/67%) | all 1.706 |
  bottom 1.737 (60%/50%) | top 1.710 (96%/50%)
=> (1) gains are strongly sublinear in wiring: sparse structured graphs get most of the benefit;
   (2) structure > edge count: ring beats a random graph with the same 16 edges;
   (3) WHERE to connect depends on expert maturity: weak/short-trained experts need low-level (bottom) links,
       strong experts only need top-layer links (96% of the gain with half the connectors).
## Stage 25 — learned topology & non-width arrangements (same frozen experts, H=600)
K=8: learned top-16 edges 2.147 (ring 2.144, rand-16 2.169; lasso all-to-all phase 2.137) | router 2.481 | serial stack 2.793 (ens 2.680, none 2.452)
K=4: learned top-8 edges **1.709** (ring 1.718, all 1.706: 96% of the gain with 2/3 of the connectors) | router 1.772 | stack 2.016 (ens 1.855, none 1.782)
=> (4) learned wiring >= best hand-designed wiring at equal budget; learned graphs form hubs around specialised experts.
   (5) The "simple joining" of prior work (token routing between experts) barely beats healing norms/head only,
       and a serial arrangement is worst: layer-wise PARALLEL cross-connections are what make composition work.
## Stage 26 — robustness. seed-1 (K=4,T=1.5k): none 2.131 chain 2.005 ring 1.948 all 1.921 | bottom 1.963 top 1.995 |
learned-8 1.949 | route 2.130 | stack 2.348 (ens 2.244). K=8 random-16 graphs: 2.169/2.173/2.151 vs ring 2.144.
Ring only in layers: K=8 bottom 2.208 / top 2.278; K=4,T=6k top 1.719 (= full ring 1.718) / bottom 1.741.
=> all Stage-24/25 conclusions replicate; placement depth is set by expert maturity and composes with sparsity.
## Stage 27 — data-matched vs permuted rings; per-layer learned graphs
K=8: data ring 2.144 vs permuted rings 2.153/2.150/2.139 ; K=4 T6k: 1.718 vs 1.710/1.707 -> ordering w.r.t. domains does NOT matter.
Per-layer learned (top-m per layer): K=8 2.140 (shared learned 2.147), K=4 1.716 (shared 1.709) -> no gain from layer-specific graphs.
Degree analysis of random graphs: worst (2.173) has an expert reading nobody + 2 experts never read; best (2.151) is
nearly balanced -> hypothesis: DEGREE BALANCE (every expert both reads and is read) is what the ring provides.
Stage 29: random 2-regular digraphs (reg1-4) vs ring.
## Stage 28 — topology at width 512 (s16_d128, K=4 d=128 T=3k): none 1.693 | ring **1.617** | all-top-layers **1.617** |
all 1.620 | learned-8 1.631 | heal_diag 1.635. => at scale sparse arrangements MATCH/BEAT all-to-all with 1/2-2/3 of the connectors.
Kaggle smoke kernel still "queued" ~1.5 h (GPU+internet on Kaggle need a phone-verified account).
## Stage 29 — degree-balance hypothesis CONFIRMED. random 2-regular digraphs: 2.153/2.150/2.144/2.158.
Regular 16-edge graphs (ring, 3 permuted rings, 4 random 2-regular) 2.149+-0.006 vs irregular random 2.164+-0.011.
=> the structural factor is DEGREE BALANCE (every expert reads and is read), not the ring shape or domain order.
## Stage 30 — degree law on regular graphs (K=8): d0 2.452 | d1 cycle 2.235 | d2 ring 2.144 | d3 hypercube 2.102 |
d4 circ2 2.072 | d6 circ3 2.034 | d7 all 2.032 -> each doubling of degree closes ~half the remaining gap; d~K/2 = all-to-all.
cycle (8 edges, regular) 2.235 beats chain (7, irregular) 2.251.
## Stage 31 — HETEROGENEOUS arrangement: hub d128 (all data, 1125 steps) + 4 spokes d32 (domains, 1500 steps)
Same phase-A compute and merged width (256) as uniform 4 x d64 (s1_domain). Exact unequal-width merge (merge_hetero).
hub alone 2.177 | ens 2.451 | none 2.154 | spokes_read_hub 2.090 | hub_reads_spokes 2.065 | all 2.006 (2.16M) |
spoke_ring+star 2.005 (1.97M) | **star 1.994** (1.57M).  Uniform 4 x d64 all-to-all: 1.923.
=> (6) the arrangement that matches the system's structure (star for hub+spokes) beats all-to-all with 27% fewer connectors;
   spoke-spoke links add nothing; both directions are needed, hub<-spokes > spokes<-hub.
   (7) at equal compute, one wide generalist + narrow specialists LOSES to uniform experts: the hub's tokens cost 4x.
Uniform 4 x d64 reference (same frozen-expert protocol): none 2.141 | star 1.963 | all 1.919.
=> the best graph follows the experts' ROLES: star when one expert is a natural hub (hetero: star >= all),
   dense/balanced among peers (uniform: all >> star).
## Stage 32 — degree-balanced learned topology (reusing the group-lasso block scores; 16 / 8 edges)
K=8: learned top-16 2.147 | in-degree-2 (R) 2.157 | balanced max-score (B) 2.146 | balanced MIN-score (A, control) 2.147 | ring 2.144
K=4 T6k: learned 1.709 | R 1.709 | B 1.705 | A 1.702 | ring 1.718 | all 1.707
=> once in- AND out-degree are balanced, WHICH edges are chosen does not matter (anti-learned = learned).
   in-degree-only regularity is not enough (R: out-degree concentrates on 2 experts -> worse).
   Degree balance is the operative principle for peer experts; roles (hub) are the exception (Stage 31/33).
## Stage 34 — DECOMPOSING a pretrained LLM (Dense-to-Topology, D2T), models <= 0.5B on the cloud box
MLP of every layer split into K modules (balanced activation-weighted assignment of neurons + one shared residual
partition); module i keeps blocks to itself and to its topology neighbours. Masking verified exact (all-to-all = dense).
Zero-shot, ~50% of MLP weights: SmolLM2-135M dense 24.5 ppl | width pruning (Wanda-style neurons) 146 |
K4 cycle 1.2e7 | + hub of 16 residual dims 3.0e6 | K2 block-diag + hub 2.6e5 | K8 hypercube + hub 3.1e8.
Qwen2.5-0.5B: dense 17.4 | width 861 | K4 cycle 4.6e5.
Exact PCA rotation of the residual stream (top-1 dim = 90% energy, top-16 = 99%) does NOT help (6e5-3e6).
=> NEGATIVE: block-sparsifying a dense pretrained model destroys it without retraining: every neuron loses part of
   its informative (low-energy) input, whereas width pruning removes whole unimportant neurons and keeps the rest exact.
   Pretrained weights have no latent block/topology structure. -> D2T needs healing; KD healing comparison in progress.
Healing (KD from the dense model, 300 steps x 2k tokens, all weights train under the mask): K4 cycle + hub16:
1.45e6 -> 380 ppl, vs width pruning 98.8 zero-shot (-> 48.8 after 200 steps). D2T stays ~8x worse after healing.
## Stage 36 — E2D for PRETRAINED models (the positive counterpart of Stage 34): compose, don't decompose
e2d/hf_merge.py: exact width merge of K same-architecture HF checkpoints (LLaMA/Qwen2: block-diagonal q/k/v/o and MLP,
concatenated heads/KV heads so GQA stays per member, GroupRMSNorm, head [U_1..U_K]/K). Verified: merged logits ==
mean of members' logits (max diff 5e-5, SmolLM2-135M + -Instruct). Members frozen (only the diagonal blocks are stored);
trainable low-rank connectors y_i += sum_j M_ij B_ij A_j x_j, B = 0 (still exact). kind=cross (members read each other)
vs diag (same budget as per-member LoRA, control). Target: Qwen2.5-0.5B + Qwen2.5-0.5B-Instruct (~1B, matched to
HRM-Text-1B) healed on FineWeb-Edu on Kaggle 2xT4 (scripts/gpu/heal_hf.py, scripts/kaggle/make_hf_kernels.py).
## Kaggle GPU: expert pretraining for the GPT-2-small-shape merge (gpt2s preset: 4 experts d192 x 12 layers)
e2d-experts-23 (2xT4, ~4.8 h, ~1.2e9 FineWeb-Edu tokens per expert): expert 2 val loss 4.755 (ppl 116),
expert 3 val loss 4.761 (ppl 117) on the WikiText-103 val slice. e2d-experts-01 still running.
## Stage 37 — what graph property predicts healing? (analysis of 40+ stored wirings, no new training)
Hypothesis: global mixing (algebraic connectivity lambda2 / spectral gap). FALSIFIED: Spearman(lambda2, gap) = -0.36 at
K=8; ring (lambda2 0.59) == random 2-regular graphs (lambda2 up to 2.6). Local degree is what matters
(min out-degree rho -0.74, edges -0.60 at K=8; edges -0.95 at K=4; edges/min-degree -1.00 on the hub run).
**Local additive degree law** (analysis/local_law.py): gap(A) = (1/K) sum_i [alpha e^{-a d_in(i)} + (1-alpha) e^{-a d_out(i)}],
normalised none=1, all=0. Fit on s4_K8 (23 wirings, 2 params): a = 0.670, alpha = 0.77, R2 0.93.
Zero-shot transfer: generalist-hub run s33_role_K8 R2 0.95, Spearman 1.00; K=4 T6k R2 0.69 (gaps there are within noise).
Consequences: (i) Jensen (e^{-ax} convex) => for a fixed edge budget, in/out-REGULAR graphs minimise the gap: the
Stage 32 "degree balance" finding is a theorem of the law. (ii) Each extra degree multiplies an expert's remaining
error by e^{-0.67} ~ 0.51. (iii) Reading matters ~3x more than being read (alpha 0.77; matches Stage 31 hub_reads > read_hub).
Residuals: hubs do better than additive (star 0.296 vs 0.444 predicted) -> an interaction term for high-degree nodes;
the unbalanced learned graph also beats its prediction (edge identity matters only when degrees are unbalanced).
Stage 38 (queued after Stage 35): pre-registered predictions for new 24-edge unbalanced graphs (see stage38.sh).
(Mon 08:32 UTC: container restart killed all local jobs. scripts/stages/resume2.sh resumes them SEQUENTIALLY:
Stage 33 K4 tail -> Stage 35 -> Stage 38 -> Stage 34 heals. The paused PTB dense run is dropped: lowest priority.)
## Stage 39 — BUS connectors: composition at cost LINEAR in K (e2d/bus.py; running)
Each merged linear gets one shared rank-r channel: expert j writes A_j x_j, expert i reads B_i * sum_{j!=i} A_j x_j
(B=0: exact ensemble at init, verified 4e-8). Cost K r (d_in + d_out) vs K(K-1) d^2 for all-to-all.
PRE-REGISTERED: the local degree law treats the bus as d_in = d_out = K-1 => predicts bus ~ all-to-all (2.03) if link
rank is not the bottleneck; a parameter-count view predicts bus@8 (1/4 of ring's params) worse than ring (2.144).
Stage 39b — ATTENTION BUS (abus@r, e2d/bus.py): a per-token DYNAMIC topology. Expert i reads sum_{j!=i} w_ij(x) v_j,
w = softmax over the other experts of q_i.k_j (rank r). Exact at init (B=0, verified). Hypothesis: with domain-specialist
experts, the informative neighbour depends on the token, so abus@8 > bus@8 at the same rank. If not, a fixed uniform
channel is enough (the local law's "everyone reads everyone" is what matters, not selection).
(Mon 08:44: second container restart; scripts/stages/resume3.sh now runs STRICTLY one experiment at a time.)
## Stage 40 — PRE-REGISTERED K-scaling test of Proposition 2 (queued after Stage 38)
K=16 experts (d=32, merged width 512). Predicted normalised gaps: cycle 0.512 | ring 0.262 | circ2 0.069
(K=8 measured 0.484 | 0.267 | 0.096). The rival hypothesis (the fraction d/(K-1) of experts read sets the gap)
predicts much larger gaps at K=16 (ring there reads 2/15 of the experts instead of 2/7).
(Mon 08:58: the cloud container now restarts at almost every new turn, so long local runs die. Stages 38-40 moved to
Kaggle CPU kernels: scripts/kaggle/make_cpu_kernels.py; the shared corpus is the private dataset e2d-toy-data (= data/).
Pushed e2d-s39a/b, e2d-s38a; e2d-s38b, e2d-s40a/b wait for a CPU slot (limit 5 concurrent CPU sessions).
The first local Stage 39 attempt crashed on a bug (masks via __getattribute__); fixed and verified on a tiny run.)
### Stage 39 results (Kaggle CPU, e2d-s39a/b; one environment, deterministic experts; results/kaggle/)
none 2.454 | bus@2 2.390 (gap 0.85, 0.03M) | bus@8 2.296 (0.63, 0.13M) | abus@8 2.262 (0.55, 0.25M) |
bus@32 2.139 (0.27, 0.52M) | ring 2.157 (0.31, 0.79M) | **abus@32 2.080 (0.13, 0.98M)** | all 2.026 (0, 2.75M)
=> PRE-REGISTERED "bus ~ all" FALSIFIED: link bandwidth limits. In the degree law the bus acts as an effective
   degree d_eff = ln(1/gap)/a: 0.24 / 0.68 / 1.98 at r = 2 / 8 / 32, i.e. d_eff ~ r^0.76 (a bandwidth power law).
=> bus@32 beats the ring with 2/3 of its params; the attention bus (dynamic per-token topology) recovers 87% of the
   all-to-all gain with 36% of its params and beats the uniform bus at equal RANK (0.13 vs 0.27).
   Open: equal PARAMS (abus@r has ~2x the params of bus@r). The power law predicts bus@64 ~ 0.105 vs abus@32 0.127
   -> e2d-s39c (bus@64, abus@16, abus@64) decides whether dynamic routing beats plain bandwidth.
Kaggle vs local drift: same seeds, but one expert differs (4.024 vs 4.007), so final bpb differs by ~0.01.
Cross-environment comparisons are therefore invalid. Stage 38 is re-run fully inside Kaggle (e2d-s38c/d, run s38_K8).
Partial (mixed environment, indicative only): bistar 2.0965 (pred 2.113), inheavy 2.1443 (pred 2.135).
### Stage 37c — local law + TWO-HOP term (analysis/local_law2.py)
Effective sources of expert i = d_in(i) + beta * h2(i), with h2 = experts reachable only in two read-hops.
Fit on s4_K8: a 0.55, alpha 0.74, **beta 0.20** (a two-hop source is worth 1/5 of a direct one). R2 0.93 -> 0.954 (fit);
zero-shot on the hub run 0.95 -> 0.972. This explains part of the hub super-additivity (spokes reach every expert in 2 hops).
PRE-REGISTERED for Stage 38, normalised gaps within the Kaggle run s38_K8 (law1 / law2):
hypercube 0.126 / 0.134 | bistar 0.193 / 0.162 | outheavy 0.198 / 0.208 | inheavy 0.246 / 0.240 | ring 0.255 / 0.269 | cycle 0.507 / 0.522
Both laws predict the order hypercube < bistar < outheavy < inheavy.
## Stage 41 — famous graph families and KNOWLEDGE-GRAPH wiring (K=16, same experts as s40_K16; kernel e2d-s41)
New topologies (e2d/merge.py): tree (binary, both ways), debruijn (binary de Bruijn digraph), smallworld (Watts-Strogatz
on circ2, p=0.2), scalefree (Barabasi-Albert m=2). Knowledge-graph wiring (run_experiment topo_kgsim<d>/kgcomp<d>):
C[i][j] = loss of expert j on expert i's shard; kgsim: i reads the d experts that know its domain best; kgcomp: the d
that know it worst (complementary). PRE-REGISTERED normalised gaps (law1 / law2), K=16:
cycle 0.512/0.532 | ring 0.262/0.284 | debruijn 0.293/0.283 | tree 0.339/0.338 | circ2 0.069/0.081 |
smallworld 0.076/0.079 | scalefree 0.169/0.118. kgsim/kgcomp: degree law predicts ~ring-like (in-degree 2) minus a
penalty for unbalanced out-degree; a "semantic structure matters" hypothesis predicts kgsim or kgcomp << ring.
Note: with h=1 every expert contributes exactly ONE attention head per layer, so the merged model is a transformer whose
heads are independently trained small models, and the wiring decides which heads talk to which.
## Stage 42 — SEQUENTIAL (boosting) vs independent experts (K=8; kernel e2d-s42)
--boost: expert k trains on its shard through the loss of the running logit-mean ensemble of experts 0..k (experts
0..k-1 frozen), so it learns what the earlier experts miss. It costs sequential time and k extra forwards per step.
Compare ens / heal_cross / ring for s42_indep_K8 vs s42_boost_K8.
### Stage 38 result, part 1 (e2d-s38c, entirely inside Kaggle: none 2.4535, all 2.0261, the same deterministic experts as s39)
hypercube 2.0953 -> gap 0.162 (pred law1 0.126 / law2 0.134) | bistar 2.1065 -> gap 0.188 (pred 0.193 / 0.162).
=> The pre-registered ORDER holds: balanced hypercube < two-hub at equal edges (24). Law1 is accurate for bistar (0.193 vs
   0.188); law2 overcorrects hubs. The earlier mixed-environment hint "bistar beats hypercube" was an artifact of the
   ~0.01 drift between local and Kaggle experts, which is why everything was re-run inside one environment.
### Stage 38 complete (all inside Kaggle; none 2.4535, all 2.0261) — PRE-REGISTERED PREDICTIONS vs MEASURED (normalised gap)
| wiring (24 edges unless noted) | measured | law1 | law2 |
| hypercube (balanced) | 0.162 | 0.126 | 0.134 |
| bistar (two hubs)    | 0.188 | 0.193 | 0.162 |
| outheavy             | 0.204 | 0.198 | 0.208 |
| inheavy              | 0.277 | 0.246 | 0.240 |
| ring (16 edges)      | 0.305 | 0.255 | 0.269 |
| cycle (8 edges)      | 0.494 | 0.507 | 0.522 |
=> The pre-registered ORDER hypercube < bistar < outheavy < inheavy holds exactly. Law1 MAE 0.024 out of sample.
   In-degree imbalance (inheavy) costs more than out-degree imbalance (outheavy): reading > being read, as alpha=0.77 says.
**Recurrence x topology:** ring@loop2 0.308 vs ring 0.305; cycle@loop2 0.487 vs cycle 0.494. Reusing the stack twice does
NOT turn a sparse graph into a denser one (circ2 would be ~0.10). Pre-registered: the LOCAL law predicted "~ring";
the multi-hop view predicted "~circ2". LOCAL confirmed.
### Stage 40 (K=16, Kaggle; none 2.3378, all 1.9432) — Proposition 2 test, part 1
ring at K=16: 2.0461 -> gap 0.261; **pre-registered law1 prediction 0.262**. The gap at fixed degree does not grow with K
(K=8 Kaggle ring 0.305), which REJECTS the rival hypothesis that the fraction of experts read sets the gap
(ring reads 2/15 at K=16 vs 2/7 at K=8). Each expert needs a fixed number of neighbours => O(K) composition holds.
cycle/circ2 at K=16 are pending (e2d-s39c40b).
### Stage 42 result — SEQUENTIAL (boosting) vs INDEPENDENT experts (Kaggle, K=8, domain shards): NEGATIVE
| | indep | boost |
| experts alone (bpb) | 2.95-4.02 | 3.04, 3.71, 8.35, 10.7, 6.77, 50.1, 8.40, 19.4 |
| ensemble (logit mean) | 2.681 | 2.885 |
| merge + heal_cross | 2.027 | 2.150 |
| merge + ring | 2.151 | 2.340 |
| phase-A wall time | 498 s (parallel) | 1577 s (sequential) |
=> Boosted experts stop being models: they become residual correctors (useless alone, up to 50 bpb), and each one only
   fixes the running ensemble on ITS OWN domain shard, distorting it elsewhere. The composition is worse at every
   stage (ensemble, healed merge, ring), and training is 3.2x slower and cannot be parallelised.
   Independent, self-contained experts are the right units for composition: modularity beats sequential coordination.
## Stage 43 — K=32 (merged width 1024): strongest test of Proposition 2 (kernels e2d-s43a/b)
Sharding at K=32: a single file is larger than 1/32 of the corpus, so all 32 shards are contiguous byte ranges in
package order (326 KB each); K<=16 sharding is unchanged. PRE-REGISTERED normalised gaps (law1 / law2):
cycle 0.512/0.532 | ring 0.262/0.284 | circ2 0.069/0.082. Ring reads 2 of 31 experts. Fraction-based rival: much larger.
### Stage 39c (Kaggle K=8; none 2.4535, all 2.0261) — bus/attention bus at higher rank
circ2 0.109 (1.57M) | abus@16 0.323 (0.49M) | **bus@64 0.070 (1.05M = 38% of all-to-all)** | **abus@64 -0.051 (1.97M)**
=> A rank-64 plain bus beats the 4-regular circulant with 2/3 of its parameters. The rank-64 attention bus BEATS
   all-to-all (2.004 vs 2.026) with 72% of its parameters. At equal params the uniform bus wins (bus@64 0.070 @1.05M vs
   abus@32 0.127 @0.98M), as the pre-registered power-law extrapolation said: dynamic routing pays only at the top end.
   Bus connectors now dominate the parameter/quality Pareto frontier of all wirings tested.
### Stage 40 complete + Stage 41 (K=16, Kaggle; none 2.3378, all 1.9432) — measured vs PRE-REGISTERED law1
cycle 0.447 (0.512) | ring 0.261 (0.262) | circ2 0.128 (0.069) | tree 0.334 (0.339) | debruijn 0.317 (0.293) |
smallworld 0.132 (0.076) | scalefree 0.208 (0.169) | kgsim2 0.298 (0.343) | kgcomp2 0.420 (0.382)
=> Rank order predicted correctly except one swap (kgsim); MAE 0.037. Fixed-degree gaps are about the same at K=8 and K=16
   (d=1: 0.494 vs 0.447; d=2: 0.305 vs 0.261; d=4: 0.109 vs 0.128), so the gap depends on the degree, not on K (Prop. 2).
   At K=16 the curve is flatter than e^{-0.67d}: cycle is better and degree-4 graphs worse than predicted.
=> Famous graph families add nothing beyond their degree sequence: de Bruijn (diameter log K) ~ ring and slightly worse
   (two nodes lose a link to self-loops); Watts-Strogatz small-world ~ circ2 (same edges); binary tree loses to the ring
   (its leaves read one expert), exactly as predicted (0.334 vs 0.339); scale-free hubs land between.
=> KNOWLEDGE-GRAPH wiring: semantic relations matter, modestly. Reading the experts that know your domain best
   (kgsim) beats its degree prediction by 0.045. Reading those that know it worst (kgcomp) loses 0.038. Both graphs have
   very unbalanced out-degree (one expert read by 13-14 others), so the law, with a small relatedness term, accounts for both.
### HRM-Text-1B under OUR protocol (e2d-bench-hrm; 0-shot log-likelihood, first 500 examples per task)
ARC-C 40.2 (norm 44.2) | ARC-E 66.8 (70.0) | WinoGrande 54.2 | BoolQ 86.2 | MMLU 53.8 | HellaSwag 36.0 (42.0); 1.18B params.
Its reported numbers (ARC-C 81.9, MMLU 60.7, HellaSwag 63.4, WinoGrande 72.4) do not reproduce under standard 0-shot
log-likelihood scoring. HellaSwag and WinoGrande are below SmolLM2-360M (54.6, 59.0); BoolQ and MMLU are the strong points.
### Kaggle GPU: e2d-experts-01 finished training (expert 0 ppl 110, expert 1 ppl 113), then the session was cancelled
after training; the checkpoints are in the output. e2d-heal pushed (merge 4 experts -> GPT-2-small shape, heal, evaluate).
### Stage 43 part 1 (K=32, Kaggle): none 2.2553 | ring 1.9799 (all-to-all and circ2 pending in e2d-s43b). Phase A 1943 s.
More experts keep helping: none 2.454 (K=8) -> 2.338 (K=16) -> 2.255 (K=32); ring 2.157 -> 2.046 -> 1.980.
### e2d-hfsmoke (CPU pipeline check of the pretrained merge): the ensemble step works (val 3.246 = exact merge), but the
two heal processes never finished; Kaggle cancelled the kernel at 12 h. Reproducing locally to find the hang.
Diagnosis: heal_hf on CPU peaks at ~6 GB while merging, then jumps past 11 GB once FineWeb streaming starts (OOM-killed
locally). On the Kaggle CPU kernel, two such processes ran side by side in 30 GB, which most likely thrashed instead of
dying. Fix: heal_hf --data wikitext103 (small parquet files loaded once) for memory-light healing; the generator gains --data.
Verified: with --data wikitext103 the same CPU heal peaks at 5.4 GB and completes (3 steps in 54 s, val 3.2463 -> 3.2455).
The pipeline itself (exact merge -> connectors -> healing -> checkpoint) works end to end.
(Mon 21:00: e2d-heal v1 failed at the merge: the experts glob /kaggle/input/*/experts/expert*.pt found nothing, because
kernel outputs mount deeper. Fixed with a recursive glob (merge_heal.py) and a 'find' printout. v2 had a quoting bug and
failed at once; v3 pushed.)
### Stage 43 complete (K=32, Kaggle): none 2.2553 | ring 1.9799 | circ2 1.9462 | **all-to-all 2.0010**
=> At K=32 all-to-all is WORSE than the ring and the circulant: its ~K^2 connector blocks (31/32 of every 1024x1024
   linear) cannot be healed in the same 600 steps, while fixed-degree wirings keep a constant cost per expert.
   bpb gained over "none" by a degree-2 ring: 0.297 (K=8) | 0.292 (K=16) | 0.275 (K=32), nearly constant;
   circ2: 0.381 | 0.344 | 0.309; all-to-all: 0.427 | 0.395 | 0.254 (collapses at K=32).
   Proposition 2 holds in its strongest form: a fixed number of neighbours per expert suffices at any K, and beyond
   K~16 dense wiring is not just costlier but worse. Normalising by all-to-all stops making sense once all-to-all is no
   longer the ceiling (the pre-registered K=32 gaps assumed it would be).
### e2d-hfmerge (Qwen2.5-0.5B + Instruct): exact merge confirmed on GPU (val 2.591 = ensemble), but both heal processes
hung until Kaggle's 12 h limit. Cause: each process merged ~2B dense params in fp32 on the CPU (~12 GB), two at once,
plus the FineWeb streaming spike, all in 29 GB RAM. Fix: build the merge directly in fp16 (verified exact to fp16
precision, 2.4e-4), --data wikitext103, start the second process 4 min later. Re-pushed (r=64, 1500 steps, 5 h).
(Mon 23:10: Kaggle weekly GPU quota of 30 h is used up. e2d-heal is still running. The fixed Qwen merge kernel is ready
in the repo and will be pushed after the weekly reset. CPU kernels continue.)
## Stage 44 (Kaggle CPU) — K=32 follow-ups: e2d-s44a bus@32, bus@64 | e2d-s44b abus@32 | e2d-s44c all/ring with H=1200
Questions: does the O(K) bus keep its advantage where all-to-all collapses? Does all-to-all recover with twice the
healing steps (an optimisation-budget effect) or not (a capacity/interference effect)?
### e2d-heal (Kaggle 2xT4): only experts 2 and 3 were mounted. e2d-experts-01 ended "cancelAcknowledged" (it hung after
training until the 12 h limit), and Kaggle does not attach the outputs of a cancelled run as a kernel source. So this is a
K=2 merge (2 x d192 x 12 layers -> width 384, 60.3M params), not the planned K=4 GPT-2-small shape.
Healing (cross connectors, 3051 steps x 128 x 1024 = 400M tokens, about 2 h):
val loss: experts alone 4.740 / 4.755 (ppl 114 / 116) | merge = logit ensemble 4.632 (ppl 103) | healed 4.342 (ppl 76.9).
=> The healed merge cuts perplexity by 25% vs the ensemble and by 34% vs each expert. That is the E2D result at GPU
   scale on FineWeb-Edu.
Downstream (our protocol, 500 per task): ARC-C 21.4 | ARC-E 41.8 | WinoGrande 49.4 | BoolQ 57.4 | MMLU 21.4 |
HellaSwag 36.6; WikiText-103 ppl 65.1 (GPT-2 124M: 24.8), LAMBADA 12.6% (GPT-2 32.1%).
A 60M model from 2 x 1.2B tokens plus 0.4B healing tokens is far below GPT-2, which saw many times more data.
TODO after the GPU quota reset: re-run e2d-experts-01 so it exits cleanly, then the K=4 merge (GPT-2-small shape).
### Stage 44b (K=32): abus@32 1.9859 with 3.93M connector params. For comparison: ring 1.9799 (~3.1M, 64 edges),
circ2 1.9462 (~6.3M), all-to-all 2.0010 (~48M). The attention bus ties the ring at similar cost and beats all-to-all
with ~8% of its connector params. bus@32/64 (s44a) and the H=1200 all-to-all test (s44c) are pending.
(Tue 03:10: Kaggle's weekly GPU quota is used up, so GPU work moves to Colab. notebooks/e2d_colab.ipynb gains
ROLE='hfmerge' (the default): exact merge of Qwen2.5-0.5B + Instruct, ensemble eval, then cross and diag healing
(1000 steps, r=64, wikitext103 + 50% benchmark-train docs), each scored on HRM's suite; results to MyDrive/e2d/hf/.
merge_hf now writes each merged tensor in place, with no second full copy, to fit Colab's 12.7 GB RAM.)
## Stage 45 — HYBRID local + global wiring (kernels e2d-s45a/b; same K=8 Kaggle experts as Stage 39)
bus@r+<topology>: the full-rank blocks of a sparse graph (local, high bandwidth) plus a rank-r bus that every expert reads
(global, low bandwidth); exact at init (verified). Runs: ring+bus16, ring+bus32, ring+abus32, cycle+bus8.
References (Kaggle K=8): ring 0.305 (0.79M) | bus@32 0.265 (0.52M) | circ2 0.109 (1.57M) | bus@64 0.070 (1.05M).
Question: are local and global channels complementary (hybrid < both parts at equal params)?
## Stage 46 — seed replication (seed 1) of the K=8 claims: none/all/ring/hypercube/bistar/inheavy/bus@32 (e2d-s46)
(Also: e2d-tpuprobe checks whether Kaggle's TPU, whose quota is separate from the GPU quota, can run our PyTorch code via torch_xla.)
## Stage 47 — ITERATIVE REFINEMENT of a composition (inspired by diffusion self-conditioning and HRM)
Motivation: Stage 38 showed that recurrence over the SAME sparse wiring does not help, because healing is local per pass.
(a) **Consensus self-conditioning** (GPT.set_selfcond, topo_<g>@scR): round 1 predicts; in round r>1 every position also
    gets softmax(previous logits).detach() @ E_merged through a zero-init per-channel gate. E_merged concatenates the
    experts' embeddings, so each expert reads the GROUP's previous answer in its own input space. Exact at init (4e-8).
    topo_none@sc2 is the purest test: experts share NO hidden-state connectors and interact only through their answers.
(b) **Global bus + recurrence** (bus@r@loopR), the HRM H/L analogue: looping did not help a LOCAL ring, but with a
    GLOBAL channel every pass lets each expert read the others' refined states. bus@r@scR combines bus and self-conditioning.
Kernels e2d-s47a (none@sc2, ring@sc2, none@sc3) and e2d-s47b (bus32@loop2, bus32@sc2), queued.
References (Kaggle K=8): none 2.4535 | ring 2.1565 | bus@32 2.1392 | all 2.0261.
### Stage 44a (K=32): **bus@64 1.9294 (4.2M connector params) is the best wiring at K=32**: it beats circ2 (1.9462, ~6.3M)
and all-to-all (2.0010, ~48M) with 9% of all-to-all's params. bus@32 1.9783 (2.1M) beats the ring (1.9799, ~3.1M).
The O(K) bus scales exactly where O(K^2) all-to-all collapses.
### Stage 45 (K=8, Kaggle; none 2.4535, all 2.0261) — HYBRID local (full-rank ring/cycle) + global (low-rank bus)
ring+bus16 2.0984 (gap 0.169, 1.05M) | ring+bus32 2.0695 (0.101, 1.31M) | ring+abus32 2.0116 (-0.034, 1.77M) |
cycle+bus8 2.1787 (0.358, 0.52M). Pure references: bus@64 0.070 (1.05M) | bus@32 0.265 (0.52M) | abus@64 -0.051 (1.97M).
=> Hybrids are NOT better than a pure bus at equal parameters (ring+bus32 at 1.31M is worse than bus@64 at 1.05M;
   cycle+bus8 at 0.52M is worse than bus@32 at 0.52M). A parameter spent on a low-rank GLOBAL channel buys more than one
   spent on a full-rank LOCAL link: rank beats locality. The bus family is the Pareto frontier at K=8 and K=32.
### Stage 46 — SEED REPLICATION (independent experts, seed 1; Kaggle K=8; none 2.4398, all 2.0281). Normalised gaps:
ring 0.326 (seed 0: 0.305) | hypercube 0.183 (0.162) | bistar 0.172 (0.188) | inheavy 0.300 (0.277) | bus@32 0.285 (0.265)
=> Replicated: in-degree imbalance hurts (inheavy is the worst 24-edge graph in both seeds); bus@32 beats the ring with
   2/3 of its params in both seeds; gaps shift by ~0.02 between seeds. NOT robust: hypercube vs bistar swaps
   (difference 0.01-0.02, within seed noise). The paper states the balanced-vs-two-hub order as within noise.
### Stage 47 — ITERATIVE REFINEMENT (Kaggle K=8, seed 0; none 2.4535, ring 2.1565, bus@32 2.1392): mostly NEGATIVE
none@sc2 2.4484 | none@sc3 2.4488 (vs none 2.4535): communicating ONLY through answers gives 0.005 bpb, against 0.297 for
a ring. Experts cannot compose through their outputs alone; hidden-state connectors are what matter.
ring@sc2 2.1456 (-0.011 vs ring) | bus@32@sc2 2.1339 (-0.005 vs bus@32): self-conditioning adds a small gain on top.
bus@32@loop2 2.1433 (+0.004 vs bus@32): recurrence does not help even with a GLOBAL channel. The pre-registered expectation
"recurrence helps once each pass carries global information" is FALSIFIED. At this scale extra passes over frozen
experts are not where the gains are; width connectivity is.
## Stage 48 — DENOISING composition / robustness to a missing expert (kernels e2d-s48a/b, K=8, --miss)
miss1 = val bpb when one expert's stream is zeroed at block 0, averaged over which expert is missing; ens_miss1 = the
ensemble of the remaining K-1 experts. @xdrop = while healing, with prob 0.5 a random expert is zeroed (expert dropout).
Questions: do wired compositions degrade gracefully, or does a missing expert break the experts that read it?
Does expert dropout buy robustness (modular, hot-swappable experts) at little cost in full-team quality?
### Stage 44c — K=32 with TWICE the healing steps (H=1200; same deterministic experts): **all-to-all 1.8367 | ring 1.8802**
=> CORRECTION of the Stage 43 reading. All-to-all's loss at K=32 with H=600 (2.001 vs ring 1.980) was a healing-BUDGET
   effect, not a ceiling: with 1200 steps all-to-all is best again. Per step both cost the same here (masked dense
   matmuls), so the fair statement is: at a SHORT healing budget fixed-degree wirings (and the bus) win, while dense wiring
   needs more steps to exploit its extra capacity, and that need grows with K (its K^2 connectors). The paper is revised.
### Stage 48 — robustness to a MISSING expert + DENOISING composition (expert dropout while healing), K=8 Kaggle
| method | full team | one expert missing | degradation |
| ensemble | 2.681 | 2.691 | +0.010 |
| ring | 2.157 | 2.405 | +0.248 |
| bus@32 | 2.144 | 2.513 | +0.369 |
| all-to-all | 2.024 | 2.205 | +0.181 |
| ring@xdrop | 2.209 | 2.281 | +0.072 |
| bus@32@xdrop | 2.215 | 2.304 | +0.089 |
| **all@xdrop** | 2.096 | **2.142** | +0.046 |
=> Wired compositions are FRAGILE: an expert that others read becomes a dependency (the bus, which sums everyone, is the
   most fragile). The plain ensemble is robust but weak.
=> Expert dropout during healing ("denoising composition") cuts the degradation 3-5x for +0.05-0.07 bpb on the full
   team. all@xdrop with an expert MISSING (2.142) still beats the plain ring with ALL experts present (2.157): the
   composition becomes modular, so experts can be dropped or hot-swapped.
## Stage 49 — K=32 at the long budget (H=1200): bus@64 (e2d-s49a), circ2 (e2d-s49b) vs all 1.837 / ring 1.880.
Question: does the O(K) bus keep pace with all-to-all once healing is long enough? Is its advantage budget-specific too?
## Stage 50 — HEALING-BUDGET curves at K=8 (e2d-s50a: H=300, e2d-s50b: H=1200; H=600 known from s39/s38)
none / ring / bus@32 / bus@64 / all at each budget. Goal: a budget-aware degree law gap(d, H) and the crossover budget
where dense wiring overtakes the bus and fixed-degree graphs (at K=32 it lies between H=600 and H=1200).
### Stage 50a (K=8, H=300): none 2.4887 | ring 2.2660 | bus@32 2.2556 | bus@64 2.2006 | all 2.1833
Normalised gaps at H=300 (H=600): ring 0.271 (0.305) | bus@32 0.237 (0.265) | bus@64 0.057 (0.070).
=> At K=8 the ORDER and even the normalised gaps are nearly budget-invariant between 300 and 600 steps; what grows is
   the all-to-all gain itself (0.305 -> 0.427 bpb). The budget crossover seen at K=32 does not appear at K=8 in this
   range. The H=1200 run (s50b) is pending.
### Stage 49 (K=32, H=1200): **bus@64 1.8169 | circ2 1.8166** | all 1.8367 | ring 1.8802
=> With the long budget, the rank-64 bus (4.2M params, ~9% of all-to-all) and the degree-4 circulant (~6.3M) still beat
   all-to-all (~48M). Only the degree-2 ring falls behind it. Refined K=32 statement: dense wiring catches up with weak
   sparse graphs once healing is long, but a wide-enough fixed-degree graph or bus beats it at BOTH budgets, with a
   fraction of the parameters.
### Stage 50b (K=8, H=1200): none 2.4310 | ring 2.0298 | bus@32 2.0222 | bus@64 1.9241 | all 1.8676
Normalised gaps at H = 300 / 600 / 1200: ring 0.271 / 0.305 / 0.288 | bus@32 0.237 / 0.265 / 0.275 |
bus@64 0.057 / 0.070 / 0.101. At K=8 the ring's gap is budget-invariant, while all-to-all gains a little more from
long budgets than the bus (bus@64's gap grows from 0.06 to 0.10). The absolute all-to-all gain grows 0.305 -> 0.427 -> 0.563 bpb.
## Stage 51 — bus at K=16 (e2d-s51a: bus@32, bus@64 on the s40_K16 experts) and the efficient + robust composition
(e2d-s51b: bus@64 / bus@64@xdrop / abus@64@xdrop with missing-expert eval, s48_K8 experts).
### Stage 51a (K=16, s40_K16 experts; none 2.3378, all 1.9432): bus@32 2.0271 (gap 0.213; ring 0.261) | **bus@64 1.9593 (gap 0.041)**
Rank-64 bus across scales: gap 0.070 (K=8) -> 0.041 (K=16) -> beats all-to-all (K=32). The O(K) bus approaches, then
overtakes, the O(K^2) wiring as K grows (bus params ~2.1M vs all-to-all ~11.8M at K=16).
### Stage 51b (K=8, s48 experts, --miss): efficient + robust composition
bus@64 2.064 / missing-one 2.422 (+0.358) | bus@64@xdrop 2.139 / 2.216 (+0.078) |
**abus@64@xdrop 2.058 / 2.142 (+0.084)** | (all 2.024 / 2.205; all@xdrop 2.096 / 2.142)
=> Recommended composition: an attention bus trained with expert dropout. It matches the most robust all-to-all
   (2.142 with an expert missing), is better with the full team (2.058 vs 2.096), and uses ~72% of the connector
   parameters at K=8 (far fewer at larger K).
### Kaggle TPU works for our code: e2d-tpuprobe ran torch_xla 2.8.0 on 8 TPU cores (JAX 0.11 also present); the toy
GPT trained 30 steps (21 s XLA compile, then ~0.03 s/step). The TPU quota is separate from the exhausted GPU quota.
(Tue 17:20: scripts/tpu/train_experts_xla.py trains experts in parallel, one per TPU core, with the same model, data
shards and schedule as the GPU script. Kernel e2d-experts-01-tpu re-trains experts 0 and 1 (1.2e9 tokens each) for
the K=4 GPT-2-small-shape merge.)
## Stage 52 — bus@128 at K=32 (e2d-s52a), abus@64 at K=16 (e2d-s52b): does bus rank keep paying at large K?
### Stage 52b (K=16): **abus@64 1.9338 (3.93M) beats all-to-all 1.9432 (~11.8M)** with a third of its connector params
(bus@64 1.9593, circ2 1.9939). The attention bus overtakes all-to-all already at K=16, and the plain bus does so at K=32.
### Stage 52a (K=32, H=600): bus@128 2.0924 (8.4M params): WORSE than bus@64 (1.929, 4.2M), and worse than all-to-all (2.001)
=> Bus rank is not monotone at a fixed healing budget: doubling the rank from 64 to 128 costs 0.16 bpb. The same capacity/budget
   trade-off seen for all-to-all at K=32 (Stage 43 vs 44c): wider channels need more healing steps. At H=600 the sweet
   spot is r~64. Open: does bus@128 recover at H=1200, as all-to-all did?
## Stage 53 — bus@128 at K=32 with H=1200 (e2d-s53): compare bus@64 1.817, circ2 1.817, all 1.837 at the same budget.
## Stage 54 — seed-1 replication of the K=32 headline (bus@64 vs all vs ring, H=600): e2d-s54a/b
### Stage 53 (K=32, H=1200): bus@128 1.9518 (H=600: 2.0924). It recovers with the longer budget but stays clearly worse than
bus@64 (1.817) and all-to-all (1.837) at the same budget. So the r=128 loss is not only a budget effect.
Hypothesis: the bus SUMS K-1=31 expert projections, so the read input to B grows with K and the wider B (fan-in r) gets
larger effective updates, which destabilises healing. Candidate fix: a MEAN bus (z / (K-1)) or a 1/sqrt(r) scale on B.
## Stage 55 — MEAN bus (mbus@r: reads the average of the other experts) at K=32, H=600: mbus@128 (e2d-s55a), mbus@64 (e2d-s55b). References: bus@64 1.929, bus@128 2.092, all 2.001.
### Stage 54 — K=32 SEED REPLICATION (seed 1, H=600): none 2.2608 | **bus@64 1.9366** | ring 1.9753 | all 2.0083
(seed 0: 2.2553 | 1.9294 | 1.9799 | 2.0010). The K=32 headline replicates exactly in order: rank-64 bus best, the ring
beats all-to-all at the short budget.
### Stage 55 — MEAN bus at K=32 (H=600): mbus@128 2.0016 (sum-bus@128 2.0924) | mbus@64 2.0573 (sum-bus@64 1.9294)
=> Normalising the read by 1/(K-1) rescues the wide bus partly (-0.09) but hurts the r=64 bus (+0.13): the mean shrinks the
   signal 31x. The right read scale lies between sum and mean (e.g. 1/sqrt(K-1)); the sum bus at r=64 stays the best.
(e2d-experts-01-tpu failed: Kaggle's TPU VM rejects xmp.spawn ("Expected 8 worker addresses, got 1"). The script now trains
the experts sequentially in one process, which the probe showed works; re-pushed.)
## Stage 56 — sbus (read scaled 1/sqrt(K-1)) at K=32, H=600: sbus@64 (e2d-s56a), sbus@128 (e2d-s56b).
### Stage 56 (K=32, H=600) — bus READ SCALE: sum vs 1/sqrt(K-1) ("sbus") vs 1/(K-1) ("mean")
r=64: sum 1.9294 | sqrt 1.9422 | mean 2.0573.   r=128: sum 2.0924 | **sqrt 1.8875** | mean 2.0016.
=> The variance-preserving scale 1/sqrt(K-1), the natural normalisation for a sum of K-1 roughly independent signals,
   is what lets bus rank scale. sbus@128 is the best K=32 wiring at the short budget (1.888, vs all-to-all 2.001 and the
   best earlier bus 1.929), with ~17% of all-to-all's connector params. The degradation of the wide sum-bus was a
   normalisation problem, not a capacity limit. Next: sbus@256, and sbus@128 at H=1200 (vs bus@64 1.817 / all 1.837).
## Stage 57 — sbus@256 at K=32 H=600 (e2d-s57a); sbus@128 at K=32 H=1200 (e2d-s57b).
(Wed 13:00: the user is running their own Kaggle kernels (santa26-elf-*) on the same account, and the 5 CPU sessions
are shared. The automatic push queue is stopped. e2d-s57b (sbus@128 at H=1200) is held and will only be pushed when
slots are free, keeping at most 1-2 research kernels at a time.)
### Stage 57a (K=32, H=600): **sbus@256 1.8554** (16.8M params, ~35% of all-to-all)
Variance-preserving bus vs rank at K=32, H=600: r=64 1.942 | r=128 1.888 | r=256 1.855 (all-to-all 2.001).
=> With the right read scale, rank keeps paying with diminishing returns (-0.054, then -0.033 per doubling). At the SHORT
   budget, sbus@256 nearly reaches what all-to-all gets with TWICE the budget (1.837 at H=1200). e2d-s57b (sbus@128, H=1200)
   is now running.
### e2d-experts-01-tpu (v2, sequential on TPU): ran and saved expert0.pt / expert1.pt, but the time-budget estimate at step 50
included the XLA compile (1.14 s/step measured vs ~0.22 s/step real), so the runs were capped at 12,670 / 19,460 steps
instead of 36,621. The experts got 35-53% of the 1.2e9-token target (expert 1 val ppl 128.6 vs 116 for the GPU experts).
Fixed: speed is now measured on steps 50-250. Re-running for equal-token experts.
### Stage 57b (K=32, H=1200): **sbus@128 1.7679**, the best K=32 wiring at the long budget
(bus@64 1.8169 | circ2 1.8166 | all-to-all 1.8367 | ring 1.8802). The variance-preserving bus beats all-to-all by 0.069 bpb
with ~17% of its connector params, and its advantage holds at both budgets (H=600: 1.888 vs 2.001).
## Stage 58 — sbus@64, sbus@128 at K=8 (e2d-s58): is the 1/sqrt(K-1) read also better at small K?
### Stage 58 (K=8, s39 experts): sbus@64 2.1362 | sbus@128 2.0638  vs  sum-bus@64 2.0559 | sum-bus@32 2.1392
=> At small K the 1/sqrt(K-1) read HURTS (r=64: +0.08) and is not needed: the sum read is best at K=8. The read scale must
   grow weaker with K and r, but neither "sum" nor "1/sqrt(K-1)" is universal. Empirically the good settings keep
   (K-1)*r*scale^2 in a middle range (K=8 sum r=64: 448; K=32 sum r=64: 1984; K=32 sqrt r=128/256: 128/256), while K=32 sum
   r=128 (3968) is too large and K=8 sqrt r=64 (64) too small. This is a conjecture to test, not a law. The paper is
   phrased accordingly.
## Stage 59 — muP-style bus read scale (pbus: scale = 20 / sqrt((K-1) r))
Reasoning: with Adam, B's update size is ~lr per entry regardless of its input scale, so the change in the bus output per
step is ~ lr * scale * |z| * sqrt(r), with |z| ~ sqrt(K-1) for roughly independent experts. The effective step therefore
scales as scale*sqrt((K-1) r), and the good settings so far keep it in ~11-45. pbus holds it at 20 for every K and r.
PRE-REGISTERED expectation: K=8 pbus@64 ~ sum-bus@64 (2.056), and pbus@128/256 improve on it; K=32 pbus@128 ~ sbus@128 (1.888).
Kernels: e2d-s59a (K=8: pbus@64,128,256), e2d-s59b (K=32: pbus@128).
(Thu 03:20: the user reserved the TPU for another project. e2d-experts-01-tpu was still QUEUED on TPU. The Kaggle CLI
here cannot cancel a session (the cancel endpoint lives on api.kaggle.com, which this environment's network blocks). Its
kernel was converted to a CPU kernel (enable_tpu=false, scripts/gpu/train_worker.py on CPU, 11 h cap). The push waits in
push_queue for a free CPU slot. CPU-trained experts will see far fewer tokens than GPU experts 2/3.)
## Review response (Thu): MoT baseline, inference cost, read scale, modularity
- Inference cost (analysis/inference_cost.py, paper "Inference cost"): at K=32 all-to-all needs 50.3M projection
  MACs/token; bus@64 5.8M (11.5%) and sbus@128 10.0M (19.8%), with LOWER bpb. The bus becomes the default connector for K>=16.
- Stage 60 (e2d-s60): MoT-style baseline (run_experiment mot@f): a target-size scaffold trained on all data, then worker k
  trains layers l%K==k inside the frozen scaffold on its shard, then reassembly and the same healing. FLOP-matched to
  E2D's phase A, with the worker step cost counted favourably for MoT (forward + backward of its own layers only).
- Stage 61 (e2d-s61): HOT-SWAP. insert_expert (e2d/merge.py, verified exact) replaces expert 0 of a healed composition
  by an independently retrained expert (same shard, other seed), without re-healing; with and without expert dropout.
- Read-scale theory: Stage 59 (muP-style pbus) is the test.
### Stage 59a (K=8, s39 experts) — muP-style read scale 20/sqrt((K-1) r): PRE-REGISTERED expectation CONFIRMED
pbus@64 2.0672 (sum-bus@64 2.0559: "~ sum") | pbus@128 2.0264 (= all-to-all 2.0261) | **pbus@256 1.9845** (beats all-to-all
by 0.042, and abus@64 2.0042). With the step-size-preserving read scale, rank pays monotonically at K=8, whereas with
1/sqrt(K-1) it did not (sbus@64 2.136). Caveat: at K=8 a rank-256 bus has MORE connector params (~4.2M) than all-to-all
(2.75M); the bus saves parameters only for K large enough. K=32 check: e2d-s59b (pbus@128; prediction ~ sbus@128 1.888).
(Thu 07:00: the CPU version of e2d-experts-01 was OOM-killed: two spawned trainers with FineWeb streaming exceeded the
CPU kernel's RAM. It is not retried, since CPU-trained experts would see a small fraction of the GPU experts' tokens anyway.
Experts 0/1 wait for the weekly GPU quota reset.)
## Stage 62 — GLOBAL WORKSPACE composition (e2d/bus.py WorkspaceBlock, run_experiment gws@r)
A persistent rank-r stream shared by all experts and carried across LAYERS (Global Workspace Theory). Before each block,
every expert reads ws (x_i += B_{l,i} ws); after the block every expert writes (ws += K^-1/2 sum_j A_{l,j} y_j). Exact
at init (B=0; verified 4e-8). Cost: 2*K*r*d per layer, ~8x less than a rank-r bus at d=32, so gws@512 ~ bus@64 in params.
Question: does memory ACROSS depth (accumulated, shared state) beat per-linear ephemeral buses at equal parameters?
Kernels: e2d-s62a (K=8: gws@64/256/512), e2d-s62b (K=32: gws@1024 ~ sbus@128 params).
### Stage 59b (K=32, H=600): **pbus@128 1.8775** (PRE-REGISTERED ~sbus@128 1.888): CONFIRMED, slightly better.
One rule, read scale = 20/sqrt((K-1) r) (Adam effective step held constant), works at K=8 (rank pays monotonically) and
at K=32. The open read-scale question is closed by a muP-style argument.
### Stage 60 — DIRECT COMPARISON WITH MoT at equal FLOPs (K=4, d=64, T=1500, H=600; Kaggle)
ens 2.246 | **E2D heal_cross 1.926** | bus@64 1.964 | dense (equal FLOPs) 2.089 | MoT f=0.5 2.239 | MoT f=0.25 2.272
MoT internals: the scaffold gets 187 (93) target-size steps under E2D's phase-A FLOPs -> scaffold bpb 3.12 (3.43);
reassembled 3.33 (4.05); healed 2.239 (2.272).
=> At equal total FLOPs, E2D beats MoT by 0.31 bpb and the dense baseline by 0.16. MoT's handicap is structural: its
   scaffold must be trained at the TARGET size, so under a fixed budget it gets K^2 fewer tokens per FLOP than E2D's small
   experts, and the reassembled layers were never trained together. Caveat: MoT is designed for a PRE-EXISTING scaffold
   (its cost already paid). A "free scaffold" variant would be a different, scaffold-subsidised regime.
### Stage 61 — HOT-SWAP (K=8, Kaggle): replace expert 0 by an independently retrained one (same shard, other seed), no re-healing
| wiring | full team | expert missing | expert swapped |
| ensemble | 2.681 | 2.691 | 2.681 |
| ring | 2.157 | 2.405 (+0.248) | 2.266 (+0.110) |
| ring@xdrop | 2.209 | 2.281 (+0.072) | 2.297 (+0.088) |
| all | 2.024 | 2.205 (+0.181) | 2.149 (+0.126) |
| all@xdrop | 2.107 | 2.154 (+0.047) | 2.238 (+0.131) |
| bus@64 | 2.070 | 2.432 (+0.362) | 2.246 (+0.176) |
| abus@64@xdrop | 2.062 | 2.147 (+0.085) | 2.189 (+0.127) |
=> Expert dropout protects against ABSENCE but not against SUBSTITUTION. A retrained expert computes in a different hidden
   basis (different seed), so the healed connectors misread it. For dropout-trained models a swap costs MORE than a missing
   expert (all@xdrop: +0.131 vs +0.047), because a zeroed stream is in-distribution for dropout and a foreign basis is not.
   Every swapped composition still beats the ensemble by a wide margin (2.15-2.30 vs 2.68).
   Hot-swap needs representation ALIGNMENT: a replacement that shares the old expert's basis (fine-tuned from it, or
   distilled), or a short re-heal of only the swapped expert's connectors.
## Stage 63 — making hot-swap work (e2d-s63, K=8): _swapft = an ALIGNED replacement (the old expert trained T/2 more steps on
its shard, a new "version" sharing the basis), no re-heal; _swaprh = an independent replacement + a short connector re-heal
(H/10 = 60 steps). Compare with _swap0 (independent, no re-heal) from Stage 61.
### Stage 62a (K=8) — GLOBAL WORKSPACE: NEGATIVE at equal params
gws@64 2.361 (0.13M) | gws@256 2.279 (0.52M) | gws@512 2.244 (1.05M)
vs bus at the same params: bus@8 2.296 | bus@32 2.139 | bus@64 2.056.
=> A persistent cross-layer shared stream is clearly worse than per-linear buses at every budget (-0.19 at 1.05M). What
   matters is how many PROJECTIONS can read the other experts (q/k/v and both MLP matmuls in every layer), not memory
   across depth. This matches the earlier negatives on recurrence and answer-space refinement: composition gains come
   from width connectivity inside each computation, not from extra state or extra passes. (K=32 gws@1024: e2d-s62b pending.)
## Stage 64 — bus PLACEMENT ablation (e2d-s64, K=8): bus@64 on only qkv / o / fc / pr / attention (qkv+o) / MLP (fc+pr).
Motivation: Stage 62 says the gains come from which projections read the other experts. This finds where the reading matters
(attention inputs, attention output, MLP in or out), to design cheaper targeted connectors.
### Stage 62b (K=32): gws@1024 1.9795 (8.4M) vs pbus@128 1.8775 / sbus@128 1.8875 at the same params. Global workspace loses
again (still below all-to-all 2.001). Negative confirmed at both K.
### Stage 63 (K=8) — HOT-SWAP THAT WORKS. Swap cost vs the full team:
| wiring | full | independent, no re-heal | ALIGNED (old expert fine-tuned) | independent + 60-step re-heal |
| ring | 2.157 | +0.192 | **+0.014** | +0.084 |
| all | 2.028 | +0.398 | **+0.006** | +0.089 |
| bus@64 | 2.061 | +0.446 | **+0.012** | +0.119 |
| abus@64@xdrop | 2.061 | +0.396 | **+0.007** | +0.102 |
(ensemble: aligned 2.663 < original 2.681; the fine-tuned expert is simply better.)
=> An UPDATED version of an expert (trained further from its own weights) can be hot-swapped into a healed composition
   almost for free (+0.006-0.014). A from-scratch replacement needs a short re-heal, which recovers ~75% of the damage in 10%
   of the healing budget. The independent-swap cost varies between runs (Stage 61: ring +0.110 vs +0.192 here) because the
   replacement's init depends on the RNG state; that is the nature of an unaligned basis.
### Stage 64 (K=8) — WHERE should experts read each other? bus@64 on one group of linears (all linears: 2.056; none 2.4535)
qkv 2.293 | o 2.327 | **fc 2.188** | pr 2.290 | attention (qkv+o) 2.216 | **MLP (fc+pr) 2.144**
=> The MLP input (fc) is the most valuable single read point: 67% of the full bus gain with ~31% of its params.
   The MLP pair gives 78%; attention alone 60%. The parts are sub-additive. Design rule: connect experts at the MLP input first.
## Stage 65 — K=32 combined design rules: pbus@256 on MLP only (fc+pr) and on fc only (e2d-s65); ref pbus@128 on all linears 1.8775 (8.4M).
### Stage 65 (K=32, H=600) — the placement rule does NOT beat spreading at equal params
pbus@256 MLP-only (fc+pr) 1.8847 (10.5M) | pbus@256 fc-only 1.9065 (5.2M) vs pbus@128 on all linears 1.8775 (8.4M).
=> Concentrating a higher-rank bus on the MLP is slightly WORSE than spreading a lower-rank bus over all linears, at more
   params. The Stage 64 rule "MLP input first" holds only for a TINY budget (one group of linears). Once there is budget
   for several groups, spreading moderate rank over every linear is the efficient choice. Paper wording adjusted.
## Stage 66 — K=64 experts (d=16, merged width 1024; byte-range shards ~160 KB): none / pbus@64 / all / ring.
PRE-REGISTERED: the muP-scaled bus beats all-to-all at K=64 (as at K=16 for abus and K=32 for bus), and the ring beats
all-to-all at the short budget (as at K=32). Kernels e2d-s66a/b.
### Stage 66 — K=64 experts (d=16, merged width 1024, H=600; Kaggle): PRE-REGISTERED predictions vs measured
none 2.5897 | ring 2.2453 (1.6M) | all-to-all 2.1919 (49.5M) | **pbus@64 2.0685 (4.2M)**
=> Prediction 1 CONFIRMED: the muP-scaled bus beats all-to-all at K=64, by 0.12 bpb with 8.5% of its connector params,
   and it is the best wiring at every K tested from 16 up (abus at 16, bus/sbus/pbus at 32 and 64).
=> Prediction 2 FALSIFIED: the degree-2 ring does NOT beat all-to-all at K=64 (2.245 vs 2.192), although it did at K=32.
   With narrower experts (d=16) a ring link carries less, and a ring reads 2 of 63 experts. A fixed tiny degree stops being
   enough, while a GLOBAL low-rank channel keeps scaling. Gains over none: pbus 0.521 | all 0.398 | ring 0.344.
## Stage 67 — pbus@64, pbus@128 at K=16 (e2d-s67): completes the muP bus across K = 8/16/32/64.
### Stage 67 (K=16): pbus@64 1.9796 (2.1M) | **pbus@128 1.9351 (4.2M)** vs all-to-all 1.9432 (~11.8M), abus@64 1.9338 (3.9M)
### SUMMARY — the muP-scaled bus vs all-to-all across K (H=600, Kaggle; one read-scale rule 20/sqrt((K-1) r), no tuning)
| K (expert d) | all-to-all bpb (params) | best pbus bpb (params) | params ratio |
| 8 (32) | 2.026 (2.75M) | 1.985 r=256 (4.2M) | 153% |
| 16 (32) | 1.943 (11.8M) | 1.935 r=128 (4.2M) | 36% |
| 32 (32) | 2.001 (48M) | 1.878 r=128 (8.4M) | 17% |
| 64 (16) | 2.192 (49.5M) | 2.069 r=64 (4.2M) | 8.5% |
=> One bus rule beats all-to-all at every K; its parameter share falls as ~1/K (O(K) vs O(K^2)), and its margin GROWS with K.
## Stage 68 — healing schedule for hierarchical E2D (e2d-s68, K=4): budget splits 600-300 / 200-500 / 1000-100 (equal FLOPs to flat H=600) vs flat heal_full / heal_cross. Review point 5: close the 0.011-0.017 bpb gap.
### Stage 68 (K=4, equal FLOPs to flat H=600) — healing schedule for hierarchical E2D
flat: heal_full 1.9294 | heal_cross 1.9197.  hier H1-H2: 600-300 1.9444 (init 1.989) | 200-500 1.9347 (init 2.105) |
1000-100 1.9722 (init **1.9159**).
=> KEY: healing each PAIR longer and merging the two healed pairs EXACTLY gives 1.9159 before any level-2 step, which is better
   than every flat schedule, with ~42% less sequential time (2 x 1000 pair steps run in parallel at 1/4 cost, = 250
   flat-equivalent steps). The level-2 FULL-parameter heal at lr 1e-3 then DAMAGES it (1.916 -> 1.972), the same disruption
   seen in Stage 11. Schedule rule: heal at the lowest level, merge exactly, and touch the top level only through connectors.
## Stage 69 (e2d-s69): hier@1000-0 / hier@1200-0 (no level-2 heal) and hierx@1000-100 / hierx@800-200 (cross-only level 2).
### Stage 69 (K=4) — hierarchical schedule: heal pairs long, merge exactly, NO top-level healing
hier@1000-0 1.9152 (500 flat-equiv FLOPs, 250 sequential) | **hier@1200-0 1.8926 (600 = equal FLOPs, 300 sequential)** |
hierx@1000-100 1.9292 (cross-only level 2 still disrupts: init 1.918) | hierx@800-200 1.9133 (init 1.950).
Flat references: heal_cross 1.9197 | heal_full 1.9294 (600 steps, 600 sequential).
=> At EQUAL FLOPs, spending the whole healing budget at the pair level and merging the healed pairs exactly beats flat
   healing by 0.027 bpb and halves the sequential time. Healing a width-128 pair costs 1/4 of a width-256 step, so the same
   FLOPs buy 4x more connector updates. Whenever the top-level merge is exact, top-level healing is optional, and at
   lr 1e-3 it even hurts. This closes review point 5 (hierarchical merge was 0.011-0.017 WORSE): with the right schedule
   it is 0.027 BETTER and twice as fast in wall-clock.
### Stage 70 (K=32, d=32) — HIERARCHICAL BUS (hbus): dense groups healed in parallel, exact merge, muP bus across groups
hbus@4-300-300-128: groups of 4 (width 128) full-healed 300 steps (group val 2.31-2.54), merged exactly (2.205), muP bus
across the 8 groups for 300 steps -> **1.949**. hbus@8-150-300-128: 4 groups of 8 -> merged 2.257 -> **1.982**.
Refs (same experts): flat pbus@128 H=600 **1.8775** (cost ~600 units), all-to-all H=600 2.001.
=> NEGATIVE at K=32: the flat bus over all 32 experts beats dense local clusters plus a bus between clusters, even though
   hbus uses 1200+300 block-diagonal step-units vs 600. Same lesson as Stage 45 (hybrids with local full-rank links add
   nothing): with tiny experts (d=32), the useful capacity is GLOBAL low-rank reading, not local dense mixing. The K=4
   hierarchical win (Stage 69) came from healing wide experts (d=64) long; groups of d=32 experts stay weak (2.31+).
   (Stage 70a: g=4 / g=2 with 150+450 still running.)
Stage 70a: hbus@4-150-450-128 1.918 (level-1 600 units + 450 bus) | hbus@2-150-450-128 1.945 (300 + 450).
=> All four hierarchical-bus schedules (1.918-1.982) lose to the flat muP bus (1.878 at ~600 units). Spending budget on
   local dense groups is worse than spending it on the global bus; more bus steps (450 vs 300) helps more than more group
   steps. Design rule: at K=32 with tiny experts, compose FLAT with a global bus; hierarchy pays only when the groups are
   strong (K=4, d=64: Stage 69).
GPU (e2d-hfmerge v2, Qwen2.5-0.5B + Instruct): both heal processes died silently after the init eval (likely OOM:
4x1024x151k fp32 logits); the ensemble eval OOMed at BoolQ (full-vocab log_softmax). Partial: ensemble ARC-C 28.2 / 33.4 (norm).
Fixed (log_softmax only at continuation positions, token-budgeted eval batches, heal bs1 x accum8, log tails); v3 pushed.
### Stage 71 (K=4) — DOMAIN-healed pairs (hierd): test of Proposition 3's ensemble gain
| schedule | pair val (full mix) | mean | merged | Delta |
| hier@600-0 (pairs heal on all data) | 2.068 / 2.060 | 2.064 | 1.987 | 0.078 |
| hierd@600-0 (pairs heal on own shards) | 2.125 / 2.264 | 2.195 | 2.005 | 0.190 |
| hierd@1200-0 | 2.044 / 2.176 | 2.110 | 1.908 | 0.202 |   (hier@1200-0: 1.893, Delta 0.073)
=> Proposition 3 holds quantitatively. Specialised pairs disagree more, so Delta rises 2.6x (0.078 -> 0.20). It does NOT
   pay: each pair loses more on the full mixture (+0.05-0.13) than Delta gains, so the result is 0.015-0.018 worse.
   Merged loss = mean - Delta is a clean accounting identity for designing schedules: an intervention helps only if
   it moves (mean - Delta) down, and specialisation trades the two terms off almost one for one.
### Stage 73 (K=4) — fraction p of own-domain batches in pair healing (1200 steps, exact merge, no level-2 heal)
p=0 1.8926 (Delta 0.073) | p=25% **1.8912** (mean 1.971, Delta 0.080) | p=50% 1.8939 (Delta 0.092) | p=100% 1.9084 (Delta 0.202).
=> The optimum is flat between 0 and 50%: mild specialisation buys exactly as much Delta as it costs in mean, and the
   0.0014 gain at p=25% is within noise. The trade-off is near one-for-one until p~50% and then turns unfavourable.
   Recommendation: heal on the full mixture (simplest); the exact merge already supplies Delta ~0.075 for free.
### GPU — pretrained merge Qwen2.5-0.5B + Qwen2.5-0.5B-Instruct (e2d-hfmerge v3, 2xT4, WikiText-103 healing, 1500 steps)
WikiText val loss: ensemble 2.591 -> cross r64 2.340 | diag control 2.356.
Suite (500/task; ARC-C norm, ARC-E, WG, BoolQ, MMLU, HS norm):
ensemble 33.4/64.2/56.2/68.4/46.2/52.4 | cross 31.6/60.8/59.0/65.4/38.0/46.8 | diag 29.8/61.0/57.0/62.8/36.8/45.8 |
Qwen-0.5B 32.4/63.6/57.0/65.2/46.2/50.8 | Instruct 33.4/63.4/57.4/67.6/45.2/51.2 | HRM-Text-1B 44.2/70.0/54.2/86.2/53.8/42.0.
=> (1) The exact merge (= ensemble) is >= the best member on 4/6 tasks for free. (2) Cross connectors beat the diagonal
   control on every task (+0.5 to +2.6) and on loss, so cross-member connections carry real information at 1B scale.
   (3) Narrow-domain healing makes the model FORGET (MMLU -8, HS -5.6), even though only connectors train, because the
   connectors can override the members' features. (4) Against HRM-Text-1B: better on WinoGrande (59.0 vs 54.2) and
   HellaSwag (52.4 vs 42.0), worse on ARC/BoolQ/MMLU. Fix in v4: --distill 1.0 (KL to the ensemble = the same model
   with connectors off, which costs no extra memory).
### Stage 74 (K=8, d=64 -> width 512) — "heal pairs long, merge exactly" SCALES UP
| method | flat-equiv FLOPs (width-512 steps) | sequential cost | val bpb |
| heal_cross (flat, 600 steps) | 600 | 600 | 1.8347 |
| hier@1200-0 (4 pairs x 1200, exact merge) | 300 | 75 | 1.8474 |
| **hier@2400-0** (4 pairs x 2400, exact merge) | 600 | 150 | **1.7324** |
Pair vals 1.83-1.86 (mean 1.843); ensemble gain Delta = 0.111 (and 0.115 for the 1200-step schedule, again nearly constant).
=> At EQUAL FLOPs the hierarchical schedule beats flat healing by 0.102 bpb at K=8 (0.027 at K=4), at 1/4 of the
   sequential time. At HALF the FLOPs it already matches flat (1.847 vs 1.835). The advantage GROWS with K: a
   width-2d pair step costs (2/K)^2 of a full step, so the same FLOPs buy K/2 times more pair-healing tokens per pair,
   and the exact top merge adds Delta ~0.11 for free (Proposition 3).
GPU: e2d-experts-01 complete (gpt2s preset, d192 x 12, 2xT4): expert 0 val ppl 113.9, expert 1 val ppl 110.1. With experts
2/3 (116/117) all four GPT-2-small-scale experts exist -> e2d-heal v4 pushed (K=4 merge to 768 x 12, heal_cross, eval vs GPT-2).
### Stage 72 (K=32) — muP bus with experts adapting at lr/10 (pbusf) and the rank law
pbusf@128 1.8756 vs frozen-expert pbus@128 1.8775 (no gain: the experts do not need to move, the bus does the work) |
pbus@256 1.8577 (vs sbus@256 1.8554). muP-bus rank law at K=32: r128 1.878 -> r256 1.858 (-0.020 per doubling).
### Stage 75 (K=8, d=64) — dispatch bug: "hier3@..." was caught by the 2-level "hier" branch (fixed: hier3 now dispatches)
What actually ran was 2-level hier with a FULL top-level heal:
pairs 1600 steps -> exact merge 1.8004 -> +400 full top-level steps 1.8119 (worse) |
pairs 2000 steps -> exact merge 1.7600 -> +200 full top-level steps 1.8471 (much worse).
With s74 (pairs 1200 -> 1.847, 2400 -> 1.732): exact-merge quality improves monotonically with pair-healing length
(1.847 / 1.800 / 1.760 / 1.732 for 1200 / 1600 / 2000 / 2400 steps). A full top-level heal at lr 1e-3 HURTS at K=8 as well,
replicating the K=4 finding (it destroys Delta, Proposition 3). The real 3-level test (hier3) is re-queued as s75b.
### Local quick test (container CPU, K=4, d=32, T=800, H=300; ONE seed, so only a preliminary signal) — shared random init
| init | smalls mean | ensemble | heal_cross | hier@600-0 |
| independent | 3.2513 | 3.0505 | 2.6652 | 2.6132 |
| **same_init** | 3.2279 | 3.0303 | **2.6300** | **2.5819** |
Shared init is 0.03-0.035 better after healing. Part of that is better experts (-0.023), but the connector gain
(ensemble -> heal_cross) is also larger: 0.400 vs 0.385. The ensemble gain over the mean expert is unchanged (0.198 vs 0.201).
So zero-cost "inheritance" (same random init, different data) does NOT reduce diversity and slightly helps
communication. To be confirmed at d=64 on Kaggle (Stage 82).

### Local quick test: shared frozen token embedding (`--shared_io`, Dec 5 11:00)
Same setup as the same_init test (K=4, d=32, T=800, H=300, seed 0). `--shared_io` = same_init + the token
embedding is shared and FROZEN during phase A (all experts read the same input coordinates).
- v1 also froze the head: smalls could not train (7.14 bpb; a frozen random head gives near-uniform logits). Dropped.
- v2 (embedding only): smalls 3.342, ens 3.149, heal_cross 2.738, **hier@600-0 2.568** (best of the three inits:
  indep 2.613, same_init 2.582) although the smalls are the worst. ens->hier gain 0.58 vs 0.44-0.45.
  A shared input language seems to make communication easier. Seed-1 replicate running; Kaggle Stage 83 queued.
- Seed-1 replicate (hier@600-0): indep 2.590, same_init 2.589, **shared_io 2.494**. Two-seed means: indep 2.602,
  same_init 2.586, shared_io **2.531** (-0.07). heal_cross (experts frozen) is worse with shared_io (2.69 vs 2.63)
  because its smalls are weaker; the gain appears only when pairs heal fully. Control running: `--freeze_emb`
  (each expert freezes its OWN random embedding) to separate "shared" from "frozen".
- **Control `--freeze_emb` (each expert freezes its OWN random token embedding, independent init)**: heal_cross
  2.614 / 2.610, hier@600-0 **2.491 / 2.487** (seeds 0/1; mean 2.489 vs indep 2.602, shared 2.531). So the gain is
  from FREEZING the input interface, not from sharing it. Smalls are worse (3.32 vs 3.23) but merge better by 0.11.
  Hypothesis: learned byte embeddings collapse to few directions; frozen random ones stay full-rank and different
  across experts, which the connectors / joint heal can exploit. Next: T=1600 probe (does it survive longer
  training?), Kaggle Stages 83 (shared_io) and 84 (freeze_emb) at d=64.
- Embedding diagnostics (seed 1, effective rank of emb.weight): per expert learned 28.4-29.6 / 32, frozen 31.5;
  concatenated over 4 experts: freeze_emb 118.5 / 128, indep 97.4, same_init 85.2, shared_io 31.5. hier ranking
  (fe < sio < si ~ ind) follows the PER-EXPERT rank, not cross-expert diversity. Learned emb rows are 2x larger
  (0.24 vs 0.11).
- T=1600 probe (seed 0): indep smalls 2.940, ens 2.647, heal_cross 2.330, hier@600-0 2.330; freeze_emb smalls
  2.989, ens 2.687, heal_cross 2.308, **hier@600-0 2.241** (-0.089). The effect survives 2x longer phase A.
- K=8 local probe (seed 0, T=800): indep heal_cross 2.416, hier@600-0 2.562; **freeze_emb heal_cross 2.368,
  hier@600-0 2.457**. 4/4 comparisons favour a frozen input embedding (K=4 two seeds, K=4 T=1600, K=8).

## Stage 77 (Kaggle): co-distillation rounds (federated E2D) — NEGATIVE
K=4 d=64, 2 rounds (round 1 distils from the round-0 ensemble). cd1 vs cd0 (plain, same steps):
ens 2.552 vs 2.274, heal_cross 1.951 vs 1.914, hier@1200-0 1.905 vs 1.876. Distilling towards the ensemble
destroys diversity (ens loses 0.28) and the merge never recovers. Inheritance via logits is the wrong channel.

## Stage 78 (Kaggle): gated bus and lottery connectors on s39_bus_K8
gbus@64 2.0670 (pbus@64 2.0672), gbus@128 2.0266 (pbus@128 2.0264): per-pair gates add nothing.
lottery@38 (1.05M connector params, top-38% of |dW| after a 200-step probe) **2.0388** vs pbus@64 2.067 at ~1.1M:
better at equal params but costs a 200-step probe and stays behind pbus@128 (2.026, 2.2M). lottery@10 (0.28M) 2.152.
Pair densities are uniform (0.36-0.39): the probe finds no preferred pairs, only preferred entries.

Kaggle: pushed e2d-s80 (DiLoCo) and e2d-s84 (freeze_emb at d=64); s76b running; hfmerge v5 queued (GPU);
Qwen3 push loop restarted. Remaining CPU queue: s81, s83, s82, s79, s75b, s76a.

### Local probes: what about the frozen interface matters? (Dec 5 11:40-11:50; K=4 d=32 T=800, seeds 0/1)
| phase-A variant | smalls | ens | heal_cross | hier@600-0 |
|---|---|---|---|---|
| independent | 3.23 | 3.04 | 2.665 / 2.632 | 2.613 / 2.590 |
| freeze_emb (std 0.02) | 3.32 | 3.11 | 2.614 / 2.610 | 2.491 / 2.487 |
| freeze_emb, emb_std 0.04 | 3.35 | 3.15 | 2.699 / 2.698 | 2.565 / 2.556 |
| **freeze_emb + freeze_head (std d^-1/2)** | 4.8 | 3.98 | **2.607 / 2.566** | **2.439 / 2.435** |
| untrained experts (T=1), control | 7.99 | 7.99 | 3.516 | 3.241 |
- Scale matters: a frozen embedding at 2x the default std loses most of the gain (rank is the same), so the
  effective-rank story is at best partial. A SMALL fixed input embedding is what helps.
- Freezing the head too (random readout, d^-1/2) makes the experts useless alone (4.8 bpb: logits restricted to a
  random 32-dim subspace) but gives the BEST merges (hier 2.437 mean vs 2.602 independent). heal_cross trains
  connectors + norms + head, so the merged model gets a learnable head over features that were trained against a
  fixed random readout. Reading: experts trained against a fixed interface do not co-adapt body and head, so their
  features are readable by others (cf. "fix your classifier"). Untrained-expert control (3.24-3.52) shows the
  experts' bodies carry the gain, not the heal alone.
- Caveat: with a frozen head the ensemble is no longer a useful model / teacher (3.98).
- Frozen IO robustness (seed 0): T=1600 heal_cross 2.306 / hier 2.234 (freeze_emb 2.308 / 2.241, indep 2.330 / 2.330);
  K=8 heal_cross **2.342** / hier **2.417** (freeze_emb 2.368 / 2.457, indep 2.416 / 2.562). Frozen IO >= freeze_emb
  everywhere; the gap over independent grows with K (hier -0.145 at K=8).
- 2x2 factorial (K=4 d=32 T=800, mean of seeds 0/1; heal_cross / hier@600-0):
  learned emb+head 2.649 / 2.602; frozen emb 2.612 / 2.489; frozen head 2.555 / 2.497; frozen both 2.587 / **2.437**.
  Both fixed interfaces help; for hier the effects are roughly additive (-0.113, -0.105, both -0.165).
- Equal-FLOP dense reference (width 128, 500 steps, seed 0): **2.671**. Independent E2D hier 2.613 (-0.06);
  frozen-IO E2D hier 2.437 (**-0.23**): the fixed interface roughly quadruples E2D's margin over dense.
  (Stored in results/loc_fe_s0/res.json as dense_flop; it does not depend on the experts.)

## Stage 84 (Kaggle): frozen embedding at d=64 (K=4, T=1500, H=600) — CONFIRMED
Same args as s68_hier_K4 (independent: heal_cross 1.9197, hier@1200-0 1.8926). With `--freeze_emb`:
ens 2.229, heal_cross **1.9109** (-0.009), hier@1200-0 **1.8528** (-0.040, best K=4 result so far), pbus@64 1.938.
Equal-FLOP dense at this scale: 2.089. Stage 85 (frozen embedding + frozen head) pushed 12:40.
- Embedding-scale dose-response with frozen IO (seed 0; heal_cross / hier): std 0.02 2.607 / 2.439, **0.01 2.544 /
  2.407**, 0.005 2.590 / 2.434 (frozen emb alone at 0.04: 2.699 / 2.565). Optimum near 0.01; the curve is shallow below 0.02.
- K=8 bus on the same experts (seed 0, pbus@64, H=300): independent 2.437, frozen IO 2.414 (-0.023). The fixed
  interface helps every composition, but least through a low-rank bus (heal_cross -0.074, hier -0.145).
- K=8 ring on the same experts (seed 0): independent 2.561, frozen IO 2.530 (-0.031). Gain by connection
  bandwidth: bus@64 -0.023, ring -0.031, all-to-all -0.074, hierarchical full heal -0.145. Readable features pay
  off in proportion to how much the reader can read: the fixed interface favours dense / full-heal compositions.

## Stage 85 (Kaggle): fixed interfaces (frozen emb + frozen head) at d=64, K=4 — CONFIRMED
ens 2.428 (experts weak alone), heal_cross **1.9020** (indep 1.9197, frozen emb 1.9109), hier@1200-0 **1.8403**
(indep 1.8926, frozen emb 1.8528), pbus@64 1.9407. Best K=4 result; -0.052 vs independent at equal FLOPs.

## Stage 80 (Kaggle): DiLoCo at equal FLOPs (K=4, d=64, T=1.5k, budget 975 width-256 steps)
dense_flop 2.1245 | diloco@50 (5 rounds) 2.9585 | diloco@25 (10 rounds) 2.7899 | diloco@50@iid 2.9614.
Each worker gets only 250 inner steps; DiLoCo needs many rounds and targets K-x-batch data parallelism, so this
regime is unfavourable to it by design, but it is E2D's regime (tiny budget, rare sync). More rounds help DiLoCo.

## Stage 76b (Kaggle): hierarchical schedule at K=16 (d=64, merged width 1024)
hier@4800-0 (8 pairs x 4800 steps, = 600 flat-step FLOPs) **1.5867** (pairs 1.70-1.72); hier@2400-0 (= 300) 1.7041.
Best number of the project. Scaling of hier at equal FLOPs (600): K=4 1.893, K=8 1.732, K=16 1.587.
Flat K=16 reference (s76a) pushed 13:45, with s86 (frozen IO at K=8 d=64) and s81 (BTX).

### Cross-expert linear readability (analysis/readability.py, seed-1 local experts, K=4 d=32)
Ridge R^2 predicting expert j's per-layer hidden states from expert i's (mean over ordered pairs and 4 layers):
independent 0.641, same_init 0.657, shared frozen emb 0.680, frozen head 0.596, frozen emb 0.579, frozen both 0.559.
Opposite of the "readable features" hypothesis: fixed interfaces make experts LESS mutually predictable, i.e. more
complementary, and lower R^2 goes with better merges (hier s1: 2.435 < 2.487 < 2.496 < 2.590), except the shared
embedding (inputs coincide by construction). Papers updated: the mechanism is complementarity, not readability.

## Stage 86 (Kaggle): fixed interfaces at K=8, d=64 — CONFIRMED (smaller margin)
ens 2.411, heal_cross 1.8329 (indep 1.8347), hier@2400-0 **1.6978** (indep 1.7324, -0.035; pairs 1.80-1.81).

## Stage 81 (Kaggle): BTX at equal FLOPs — BTX wins when a shared seed exists
Shared seed (750 steps on all data, then T=1500 per expert), K=4 d=64:
E2D ens 2.100, heal_cross 1.868, hier@1200-0 1.834 | BTX (avg non-FFN + top-2 MoE of expert FFNs, 0.63M params)
600 steps 2.092, **btx@x8 (4800 steps, ~E2D heal FLOPs) 1.807**.
Independent experts (naive BTX on s68): btx 2.563, btx@x8 1.857 vs E2D hier 1.893 (indep) / 1.840 (frozen IO).
Takeaways: (1) with a shared seed, BTX's long fine-tune of a small MoE is the best K=4 method and gives a 5x
smaller model; (2) without a shared seed, E2D with fixed interfaces wins; (3) a shared seed also helps E2D
(hier 1.834 vs 1.893), but costs a synchronised seed phase. BTX's fine-tune is sequential (4800 steps) while E2D's
pairs heal in parallel (1200 sequential).
Pushed e2d-s87 (frozen IO K=16) and e2d-s75b (three-level hierarchy).

### Local: BTX with zero-cost inheritance (K=4 d=32 T=800, seed 1, btx@x8 = 2400 small-MoE steps ~0.83x E2D heal FLOPs)
independent 2.556 (E2D hier 2.590) | same_init 2.429 (E2D hier 2.589) | shared_io (same init + shared frozen emb)
**2.362** (E2D hier 2.494; frozen-IO E2D 2.435). Zero-cost inheritance makes BTX-style weight averaging work
WITHOUT a seed phase; shared_io + BTX is the best K=4 local result. Equal-FLOP dense 2.671. K=8 check running.
- K=8 (seed 0): BTX@x8 on independent experts 2.495 (E2D heal_cross 2.416); on shared_io experts **2.309**
  (E2D shared_io heal_cross 2.523 / hier 2.519; frozen-IO E2D heal_cross 2.342). At K=8 BTX@x8 also costs ~5x fewer
  FLOPs than E2D's width-256 healing (top-2 sparse count). Honest conclusion: when experts can share a (free) random
  init and input code, averaging + MoE (BTX) beats concatenation and yields a K/2.. smaller model. E2D keeps the edge
  only when experts share nothing. Kaggle s83 (K=4) and s88 (K=8) re-defined to test this at d=64.
- T=1600 (K=4, seed 0): independent BTX@x8 2.406 (E2D 2.330); shared_io BTX@x8 2.280, E2D shared_io hier 2.296,
  **frozen-IO E2D hier 2.234**. The BTX advantage REVERSES with longer expert training: T=800 BTX(sio) beats
  frozen-IO E2D by 0.073, T=1600 E2D wins by 0.046. As experts diverge, weight averaging degrades; concatenation
  does not. The realistic regime (long expert training) favours E2D with fixed interfaces.

## Stage 76a (Kaggle): flat K=16 reference (d=64, merged width 1024, 51M params)
heal_cross (600 steps) **1.8624** vs hier@4800-0 1.5867 at equal FLOPs: -0.276. Hierarchical advantage at equal
FLOPs grows with K: 0.027 (K=4), 0.102 (K=8), **0.276 (K=16)**; sequential time 1/2, 1/4, 1/8 of flat.
Pushed e2d-s88 (shared_io + BTX at K=8 d=64). s87, s75b running.

## Stage 75b (Kaggle): three-level hierarchy at K=8 d=64 — NEGATIVE
pairs H1 -> merge to quads -> heal quads H2 -> exact merge; equal FLOPs (600 flat steps).
hier3@1600-400 1.7706 (quads 1.840->1.839, 1.834->1.829), hier3@2000-200 1.7791 (quads 1.813->1.850, 1.795->1.838:
quad healing HURTS) vs two-level hier@2400-0 **1.7324**. Mid-level healing does not pay; spend the whole budget at the
lowest level and merge exactly above it. Pushed e2d-s83.
- T=1600 seed-1 replicate: frozen-IO E2D heal_cross 2.295, hier **2.238**; shared_io hier 2.280, BTX@x8 2.253.
  Two-seed means at T=1600: frozen-IO E2D hier **2.236** vs shared_io BTX 2.267 (E2D ahead in both seeds, by 0.046/0.015).

## Stages 83 + 88 (Kaggle): zero-cost inheritance (shared_io) at d=64, E2D vs BTX
| | ens | heal_cross | hier | btx@x8 (4800 steps) |
|---|---|---|---|---|
| K=4 | 2.245 | 1.929 | 1.846 | **1.805** |
| K=8 | 2.244 | 1.842 | **1.696** | 1.790 |
K=4: BTX on free shared-init experts matches seeded BTX (1.807) and beats E2D (best frozen IO 1.840).
K=8: E2D hierarchical wins by 0.094, BUT btx@x8 used only ~21% of E2D's healing FLOPs at K=8 (top-2 count);
Stage 89 runs btx@x40 (~equal FLOPs) with its eval curve. shared_io E2D ~ frozen-IO E2D at d=64 (1.846/1.840, 1.696/1.698).
GPU: e2d-hfmerge (Qwen2.5 merge with self-distillation, v5) finally RUNNING since ~20:00.

### Local: hybrid hbtx (BTX inside groups, exact merge of the groups), K=8 shared_io, T=800 seed 0 — NEUTRAL
hbtx@4@x8 (2 groups of 4, 2400 steps each, parallel) 2.311; hbtx@2@x8 (4 groups of 2) 2.371; plain btx@x8 2.309.
Grouping does not help BTX here; exact merging of BTX groups only adds ensemble gain that the shared trunk already
captures. Not pursued further unless BTX degrades (long training / large K, see Stage 89).

## Stage 82 (Kaggle): shared random init at d=64, K=4
ens 2.237, heal_cross 1.9133 (indep 1.9197), hier@1200-0 1.8787 (indep 1.8926), pbus@64 1.9406. Small gain, as in
the local probe. Ranking of free inheritance at d=64 (hier): independent 1.893 > same_init 1.879 > shared_io 1.846 >
frozen IO 1.840.
- GPU 21:51: e2d-hfmerge-q3 pushed (Qwen3-0.6B-Base + Qwen3-0.6B, mix 0.5, distill 1.0, WikiText-103, r64 / r128); e2d-hfmerge v5 (Qwen2.5 + self-distillation) running.

## Stage 87 (Kaggle): fixed interfaces at K=16, d=64 — CONFIRMED, new best
hier@4800-0 **1.5589** (independent 1.5867; pairs 1.67-1.70 vs 1.70-1.72), hier@2400-0 1.6708 (independent 1.7041).
Fixed-interface gain at equal FLOPs (hier, d=64): K=4 0.052, K=8 0.035, K=16 0.028-0.033. Best number of the project:
1.559 bpb (merged width 1024, 51M params) vs flat cross-healing 1.862 and the independent-expert hierarchy 1.587.

## GPU hfmerge v5 (Qwen2.5-0.5B + Instruct, cross r64, WikiText-103 + self-distillation λ=1, 1500 steps)
cross: ARC-C 30.8, ARC-E 63.6, WG 57.4, BoolQ 67.0, MMLU 44.0, HS 50.0 | diag: 31.0/63.0/56.8/63.0/41.6/51.0 |
ensemble 33.4/64.2/56.2/68.4/46.2/52.4. Self-distillation fixes most forgetting (MMLU 38.0 -> 44.0) and cross > diag
on 5/6, but healing still does not beat the exact merge except on WG. Qwen3 run (mix 0.5 + distill) running.

## Stage 89 (Kaggle): equal-FLOP BTX at K=8 (shared_io, d=64) — BTX WINS CLEARLY
btx@x40 (24000 steps, ~ E2D healing FLOPs, 1.16M params) **1.5879** vs E2D hier 1.696 (12.9M params).
Even close to the K=16 E2D best (1.559). Open question: is this the experts or just a long fine-tune of a small model?
Stage 91 (small_flop: ONE d=64 model trained for all FLOPs) pushed to answer it.

## Stage 90 (Kaggle): seed-1 replication at d=64, K=4
independent heal_cross 1.9242 / hier 1.8858; frozen IO heal_cross 1.9062 / hier **1.8382**.
Two-seed means: hier 1.889 -> 1.839 (-0.050), heal_cross 1.922 -> 1.904. Fixed-interface gain replicates.

## Stage 79 (Kaggle): snapshot E2D (final + mid-training checkpoints of the same 4 workers, K=8 members)
ens4_final 2.246, ens4_mid 2.567, mid checkpoints alone 2.860, 8-member ens 2.355 (worse than 4 finals);
hier@600-0 2.041, hier@1200-0 1.917 (= 300 flat units). Mid-training snapshots are too weak to add value: NEGATIVE.
  At equal absolute healing FLOPs (2400 width-128 pair-steps) snapshot hier@600-0 2.041 vs the plain K=4 hier@1200-0 1.893: the mid checkpoints cost healing budget without adding enough.

### Local: compute-optimal baseline (small_flop) — SOBERING (K=4 d=32 T=800, seed 0)
ONE d=32 model trained sequentially for the whole FLOP budget (K*T + H*c_b/c_s = 8000 steps): **2.203**.
It beats every composition at equal FLOPs: BTX(shared) 2.362, frozen-IO E2D hier 2.437, flat E2D 2.649, wide dense 2.671.
At equal WALL-CLOCK (E2D hier = T + H1 x pair cost = 3200 small steps): single small 2.441 vs frozen-IO E2D 2.437 (tie).
Interpretation: at this scale the compute-optimal model is SMALL; the wide dense baseline used so far is compute-
inefficient, so "E2D beats dense at equal FLOPs" mostly reflects that. Composition's real advantage is parallelism
without communication (K workers, none of which can train the single model faster), not FLOP efficiency. Kaggle
Stage 91 repeats this at d=64 (K=4, K=8). Papers updated with this caveat.
- GPU e2d-hfmerge-q3 (Qwen3-0.6B-Base + Qwen3-0.6B): ensemble 32.8/61.6/59.2/69.2/40.0/49.6 (ARC-C/ARC-E/WG/BoolQ/MMLU/HS);
  both heal runs OOM on T4 (T=1024). Not re-run (GPU reserved for promising full-mode runs).

## Stages 91 + 92 (Kaggle, d=64): compute-optimal single small model vs compositions — CROSSOVER
ONE d=64 model trained for the whole budget: K=4 (15600 steps) **1.777**; K=8 (50400 steps) **1.697** (curve flat:
1.700 at 45k). Equal-FLOP comparison: K=4 single 1.777 < BTX(shared) 1.805 < E2D frozen IO 1.839;
K=8 BTX@x40 shared **1.588** < BTX@x40 independent 1.613 < single 1.697 ~ E2D frozen IO 1.698.
Equal wall-clock (single model at T + pair-heal time; mid-schedule values): K=4 1.961 vs E2D 1.839; K=8 1.889 vs 1.698.
So: the small model saturates as the budget grows; at K=8 the MoE composition (BTX) beats the compute-optimal
baseline even from independent experts, E2D ties it, and at equal wall-clock both compositions win clearly.
Stage 93 (single model at the K=16 budget) pushed to compare with E2D K=16 1.559.

## Local: jointly ORTHOGONAL frozen interfaces (--orth_io) — NULL
Idea: if fixed interfaces help through complementarity, make the experts' private frozen emb/head codes jointly
orthogonal (one V x Kd orthonormal frame split by columns) so the merged interface has no redundant directions.
K=4 (2 seeds, cross / hier): orth 2.583 / 2.441 vs random frozen IO 2.587 / 2.437 (tie).
K=8 (2 seeds): orth 2.328 / 2.396 vs 2.333 / 2.407 (seed 0 favoured orth by 0.02, seed 1 by -0.002): within noise.
Ensemble is better with orth (3.74 vs 3.87) but that does not carry over. Random codes in K d <= V dims are already
nearly orthogonal; the gain of fixed interfaces is not geometric. Back to the bandwidth / inheritance line.

## Local: BTX on experts sharing a frozen embedding AND a frozen head — POSITIVE (small)
(Bug found first: with --shared_io --freeze_head the frozen head was re-drawn from the per-expert RNG, i.e. private;
those runs are kept as loc_sio_privh_* : BTX 2.375 / 2.327, slightly worse than shared emb only. Fixed: the frozen head
now uses its own generator, shared under same_init.)
BTX@x8, d=32 T=800, shared frozen emb vs shared frozen emb + shared frozen head:
K=4 seed1 2.362 -> 2.321, seed0 2.370 -> 2.345 (mean 2.366 -> 2.333);
K=8 seed0 2.309 -> 2.279, seed1 2.273 -> 2.262 (mean 2.291 -> 2.271). 4/4 pairs improve.
Reading: for BTX (which AVERAGES the non-FFN weights), a common frozen output code is useful inheritance: the experts
keep a common language at both ends, so averaging their attention/norms is less destructive. The opposite of E2D,
where PRIVATE interfaces help (complementarity). Kaggle Stage 95 tests it at d=64 K=8 BTX@x40 (ref 1.588).

## Local: TETHERED experts (--tether) — NEGATIVE
Pull every non-MLP weight towards the shared init each phase-A step (p += t (p0 - p)), so attention/norms stay
averageable for BTX while FFNs specialise; no communication. K=4 d=32 T=1600, shared frozen emb + head, seed 0:
| tether | ens | BTX@x8 | E2D hier |
|---|---|---|---|
| 0 | 3.867 | 2.264 | 2.287 |
| 0.001 | 4.170 | 2.302 | 2.343 |
| 0.01 | 5.251 | 2.487 | 2.756 |
Tethering cripples the experts more than it helps averaging. Side results: at T=1600 the shared frozen head again
helps BTX (2.264 vs 2.280 with shared emb only), while E2D prefers private interfaces (shared emb+head 2.287 vs private
frozen IO 2.234). E2D with private frozen IO remains the best composition of long-trained experts at this scale.

## Stage 93 (Kaggle): single small d=64 model at 60% of the K=16 budget — E2D WINS AT EQUAL FLOPs
small_flop@0.6 = 106,560 steps: val 1.763 (32k), 1.743 (43k), 1.718 (53k), 1.701 (64k), 1.693 (75k), 1.682 (85k),
1.677 (96k), **1.678** (107k). Flat. E2D K=16 hierarchical: frozen IO **1.559**, independent 1.587.
So at K=16 composition beats the compute-optimal single small model by 0.09-0.12 bpb with no more FLOPs; the margin
grows with K (K=4: -0.06, K=8: 0.00, K=16: +0.12 for E2D frozen IO). Papers updated.

## Local: crossover vs K at d=32 (T=800, equal FLOPs; E2D = hierarchical, H1 = H K/2, frozen IO)
| K | single small (steps) | E2D frozen IO | E2D independent | margin (single - E2D fIO) |
|---|---|---|---|---|
| 4 | 2.203 (8k) | 2.437 | 2.602 | -0.23 |
| 8 | 2.102 (25.6k) | 2.198 | – | -0.10 |
| 16 | 2.043 (89.6k, still -0.004 / 9k steps) | **1.968** | 2.073 | **+0.075** |
Same pattern as Kaggle d=64 (-0.06 / 0.00 / +0.12): the single small model saturates, the composition keeps scaling
with K, and fixed interfaces move the crossover earlier.

## Stages 94 + 95 (Kaggle d=64)
- s94: BTX@x40 (24k MoE steps, about 1/4 of E2D's healing FLOPs at K=16) on shared-seed (shared_io) K=16 experts: **1.577**
  (curve 1.662 / 1.611 / 1.588 / 1.577 at 9.6k / 14.4k / 19.2k / 24k, still falling). E2D frozen IO hier K=16 1.559;
  single small model 1.678. BTX barely gains from K=8 (1.588) to K=16 (1.577), E2D gains 0.14 (1.698 -> 1.559).
- s95: BTX@x40 K=8 with shared frozen emb AND head: 1.592 vs 1.588 with shared emb only. The small local gain of the
  shared frozen head (4/4 pairs, ~0.02-0.03) does NOT transfer to d=64.
- Stage 97: BTX@x60 at K=16 (longest that fits the 12 h kernel limit) to see whether BTX catches E2D.

## Stage 96 (Kaggle): seed-1 replication of E2D frozen IO K=16 — REPLICATES
hier@4800-0, d=64, K=16, private frozen emb+head, seed 1: **1.567** (seed 0: 1.559; mean 1.563). Pairs 1.679-1.702.
Still 0.11 below the saturated single small model (1.678). Local K=32 (d=32): E2D frozen IO hier 1.794 (single small
baseline still running).

## Local: crossover at K=32 (d=32, T=800, equal FLOPs) — margin keeps growing
E2D frozen IO hier@4800-0: **1.794**. Single small model, 332,800 steps: 2.130 (33k) ... 2.015 (300k), **2.009** (333k).
Margin single - E2D: K=4 -0.23, K=8 -0.10, K=16 +0.075, K=32 **+0.215**.

## Local: K=32 hierarchical vs flat muP bus on the SAME frozen-IO experts (d=32, T=800, equal FLOPs)
hier@4800-0 (16 pairs x 4800 steps, exact merge): **1.794**. pbus@128 flat (300 merged steps, 8.4M connector params):
2.164 (curve 2.736 / 2.529 / 2.356 / 2.227 / 2.164, still falling fast). At K=32 the flat budget is only 300 steps of
the width-1024 model; the pure two-level schedule gives each pair 16x more steps. The earlier "hierarchy loses to a flat
bus at K=32" result came from schedules that also spent budget on a top-level bus phase; papers qualified accordingly.

## Local: K=32 independent experts (d=32, T=800), hier@4800-0: 1.852 (frozen IO 1.794; single small 2.009)
Fixed-interface gain at equal-FLOP hierarchical healing SHRINKS with K: d=32 K=4 0.165, K=16 0.105, K=32 0.058;
d=64 K=4 0.053, K=8 0.034, K=16 0.028. (The earlier "gain grows with K" was at half-budget healing.) Even independent
experts beat the single small model at K=32 by 0.157. Papers corrected.
- K=8 independent, equal-budget hier@1200-0: 2.347 (frozen IO 2.198): gain 0.149. d=32 series: 0.165 / 0.149 / 0.105 / 0.058.

## Local: who should be paired in the hierarchical merge? — does not matter (d=32, T=800, frozen IO, equal FLOPs)
hier (neighbouring shards) / hierf (far: i with i+K/2) / hierp1 (random permutation):
K=8 hier@1200-0: 2.198 / 2.195 / 2.192; K=16 hier@2400-0: 1.968 / 1.968 / 1.970. All within 0.006 (seed noise ~0.02).
Consistent with the degree-balance law: in a pair each expert reads exactly one partner, the identity is second order.

## Stage 97 (Kaggle): BTX K=16 shared_io, x60 (36k steps, 3/8 of E2D healing FLOPs): **1.562** — ties E2D
Curve ... 1.568 (28.8k), 1.562 (36k). E2D frozen IO hier: 1.559 / 1.567 (two seeds). BTX model 2.2M params vs E2D merged 51M (23x).
At K=16 BTX and E2D are equal in quality; BTX cheaper to serve, E2D needs no shared start. s98 (full-budget single
small) still running.

## Local: BTX vs the SAME MoE trained from scratch (d=32, T=800, K=8, equal FLOPs) — the MoE architecture wins, not the experts
btx@x64 (19200 fine-tune steps on shared-init experts, ~equal FLOPs): **1.816** (curve 2.138 / 1.969 / ... / 1.816).
moe_flop (same top-2 MoE, shared attention + 8 FFNs, 300k params, random init, all data, 25600 steps = phase A + heal
budget, slightly MORE FLOPs than BTX since phase A is dense-small): **1.762**.
Single small (70k params) full budget 2.102; E2D frozen IO hier 2.198. => BTX's win over the single model is MoE capacity;
independent training + upcycling costs 0.05 vs joint training. New bar for composition: match joint training of the same
architecture. K=16 pair (btx@x256, moe_flop) running.

## Stage 98 (Kaggle): single small model, FULL K=16 budget (177.6k steps, d=64): **1.657**
Curve 1.822 (17.8k) / 1.754 / 1.741 / 1.714 / 1.697 / 1.688 / 1.676 / 1.666 / 1.662 / 1.657, still creeping (-0.005 per
18k). E2D frozen IO hier 1.559 / 1.567 and BTX x60 1.562 beat it by ~0.1 at equal FLOPs (s93's 60% run: 1.678).
Pending: s100 MoE from scratch at K=16 (the stronger control, local K=8: MoE 1.762 < BTX 1.816).

## Kaggle GPU e2d-sft: task experts from one base + BTX vs HRM-Text-1B — mean 59.7 vs 58.4 (see docs/HRM_TEXT.md)
BTX top-2 (1.12B): ARC-C 50.8, ARC-E 75.0, WG 64.6, BoolQ 77.2, MMLU 45.6, HS-norm 45.0. HRM: 44.2/70.0/54.2/86.2/53.8/42.0.
Weight soup (494M) 59.4. Ahead on 4/6 tasks, behind on BoolQ, MMLU; within noise on the mean; in-distribution SFT.
Control queued: e2d-sft-mtl (one model on all groups, 4500 and 1500 steps).

## Local: K=16 BTX vs MoE from scratch (d=32, both ~1/4 of the equal-FLOP budget) — joint training wins again
btx@x64 (19200 steps): **1.782**; moe_flop@0.25 (22400 steps, 563k params): **1.742**. (E2D full budget 1.968, single 2.043.)
Gap 0.040 at K=16 vs 0.054 at K=8. Next: how much communication during phase A closes it (periodic averaging of the
shared non-FFN weights, R rounds).

## Local: communication during phase A (--sync R: average shared non-FFN weights R times, FFNs private) — does NOT help
K=8, d=32, T=800, shared_io, then btx@x64: R=0 1.816; R=4 **1.848**; R=16 **1.825**; R=64 **1.848** (MoE from scratch 1.762).
BTX init improves (4.64 -> 3.50-3.59) but the endpoint does not; ensemble loses diversity (3.161 -> 3.226-3.238).
Reading: K parallel workers convert compute into a K x larger batch, not K x more steps; at this scale (below the critical
batch size) sequential joint training of the same architecture wins. Composition can only pay where the budget exceeds
what one sequential run can absorb (the K>=16 crossover vs the single small model) - and even there joint MoE is the bar.

## Local: batch-size test of the reading above — SUPPORTED
Same MoE from scratch, equal FLOPs, batch x1 / x2 / x8 (steps 25600 / 12800 / 3200): **1.762 / 1.776 / 1.846**.
8 independent workers + BTX (1.816) and sync variants (1.825-1.848) sit between x2 and x8: independent training buys batch,
not steps. Implication: composition of independently trained models can only match joint training once the per-worker
batch is below the critical batch size of the joint run (larger models / longer training) - a scale question, not an
arrangement question.

## Kaggle s99/s100: MoE from scratch at width 64 — the joint control SATURATES, composition catches up / wins
s99 (K=8, d=64, T=1.5k, equal FLOPs, 50.4k steps, 1.16M params): curve 1.814 (5k) / 1.656 (15k) / 1.614 (25k) /
**1.595 (35k)** / 1.597 (45k) / **1.596** final. Refs: BTX shared-init 1.588, BTX indep 1.613, E2D 1.698, single 1.697.
=> at d=64 the 0.054 gap of d=32 (MoE 1.762 vs BTX 1.816) is gone: BTX 1.588 vs MoE 1.596 (tie within seed noise ~0.008).
s100 (K=16, d=64, 20% of the equal-FLOP budget, 35.5k steps, 2.2M params): 1.868 / 1.649 / **1.589 (25k)** / **1.586**.
Refs: E2D 1.559 / 1.567 (2 seeds), BTX x60 1.562, single small full budget 1.657.
=> joint MoE plateaus at ~1.586 (-0.003 per 10k steps) while E2D and BTX reach 1.56: **composition beats the joint
architecture by ~0.025 bpb** at K=16, d=64 (caveat: MoE got 20% of the budget, but it has flattened; its cosine schedule
completed). Reading: the joint run hits a plateau (the corpus is repeated many epochs at these budgets); independent
experts on domain shards + composition keep improving - an ensemble/regularisation regime. Together with the batch test:
independent training loses when the joint run is step-limited (small d, short budget) and wins when it is
capacity/data-limited. Next: confirm with the full-budget MoE at K=16 (GPU or long CPU) and a train-val gap check.
Caveat (checked): corpus = 10.9M bytes; MoE s99 50k steps x 32 x 128 = 205M tokens ≈ 20 epochs. The regime where
composition wins is MULTI-EPOCH / data-limited. Hypothesis to test next: composition = regulariser under repetition;
test on a single-epoch corpus (FineWeb-Edu slice) at the same scale, and track train-vs-val gap of the joint run.

## Local: late branching (moebranch@f, d=32 K=8, equal FLOPs) — NEGATIVE
Joint MoE for f of the budget, then 8 branches on domain shards (each (1-f)/8 of the steps), then weight average.
| f | joint at branch point | branches (each, val) | averaged | joint continued |
| 0.25 | 1.936 | 2.22-3.34 | **2.064** | - |
| 0.5 | 1.825 | 2.05-2.89 | **1.895** | 1.765 (@seq) |
| 0.75 | 1.786 | 1.95-2.46 | **1.821** | 1.762 (full joint) |
Averaged branches are WORSE than the joint checkpoint they started from (+0.04 to +0.13): domain-shard branches drift
apart and the average loses more than the branches learnt. Cost shrinks with f but never turns positive. With the
sync/batch results: on the step-limited side every form of splitting the run loses; composition only pays in the
saturated / data-limited regime (s99/s100). Not pursuing branch-and-average further.

## Kaggle s102: data-limited test (1/8 of the files = 1.82 MB, d=32 K=8, equal FLOPs) — HYPOTHESIS CONFIRMED
ens 3.195; **BTX x64 2.095**; MoE from scratch 2.132; single small 2.200. On the full corpus the order was the reverse
(MoE 1.762 < BTX 1.816 < single 2.102). With ~6x more repetition the joint run overfits/saturates and the composition of
independently trained domain experts wins by 0.037 bpb at the same width, same FLOPs. => The variable is data repetition
(epochs), not width: composition = a regulariser in the data-limited regime.
s101 (MoE 4x budget, 3 batch sizes) hit Kaggle's 12 h limit before the first method finished; dropped (subsumed by s102).

## Kaggle e2d-sft-mtl: multi-task control for the HRM result — composition adds ~1.3 points over MTL
One Qwen2.5-0.5B fine-tuned on ALL groups with the same recipe: 1500 steps (x_all1) and 4500 steps (x_all3 = the total
SFT compute of the 3 experts). Same eval (500/task; ARC-C norm, ARC-E acc, HS norm):
x_all1: 47.8 / 77.2 / 60.8 / 75.0 / 40.6 / 39.2 = **56.8**; x_all3: 52.8 / 77.6 / 62.6 / 75.4 / 41.8 / 40.0 = **58.4**.
vs soup 59.4 (same 494M params), BTX top-2 59.7 (1.12B), HRM-Text-1B 58.4.
=> At equal SFT compute, separately trained task experts composed (soup or BTX) beat one multi-task model by 1.0-1.3
points (the mean of 6 tasks x 500 has SE ~0.9, so ~1.4 sigma - suggestive, not conclusive). MTL alone ties HRM;
the margin over HRM comes from composition. Note MTL hurts HellaSwag (40.0 vs base 50.8) while experts+soup keep it.

## Kaggle s103/s104: corpus-size sweep — crossover at ~30 epochs
d=32 K=8 equal FLOPs, joint run = 25600 x 32 x 128 = 105M bytes. Corpus 10.45 / 5.50 / 3.32 / 1.82 MB = 10 / 19 / 32 / 58 epochs.
MoE joint 1.762 / 1.826 / 1.916 / 2.132; BTX 1.816 / 1.869 / 1.912 / 2.095; gap BTX-MoE +0.054 / +0.043 / -0.004 / -0.037.
Monotone in repetition; tie at ~30 epochs (analysis/fig_epochs.py -> paper/figures/fig_epochs.pdf).
CORRECTION (same day, from the eval curves): at 1/8 corpus the joint MoE OVERFITS - best 2.073 at 12.8k of 25.6k steps,
final 2.132; BTX best 2.085, final 2.095. With early stopping on both (best checkpoint): gap BTX-MoE = +0.054 / +0.045 /
-0.004 / +0.012. So joint training still ties or wins at d=32 at every corpus size; composition's advantage under
repetition is robustness to overfitting (MoE +0.059 past its best vs BTX +0.010), not a better optimum. Papers corrected,
figure shows both final and best checkpoints. The d=64 K=16 result (E2D 1.559 vs MoE 1.586) stands: that MoE curve is
monotone (no overfitting) but it got 20% of the budget.

## Kaggle e2d-sft-x: experts on HELD-OUT tasks (no evaluated benchmark in training) — no transfer
Qwen2.5-0.5B experts on RACE / SciQ+OBQA+QASC / CSQA+SIQA, same recipe. (ARC-C n, ARC-E, WG, BoolQ, MMLU, HS n; mean)
reading_x 40.2/71.6/60.8/51.6/42.0/49.6 = 52.6; knowledge_x 43.4/69.8/56.8/37.0/28.6/50.0 = 47.6; common_x 37.0/70.6/60.0/54.6/21.8/51.8 = 49.3;
soup 46.8/74.6/59.2/47.2/35.4/51.8 = 52.5; BTX top-2 44.2/72.6/59.2/47.8/34.0/51.8 = 51.6 (base 52.7).
=> composition of held-out experts does NOT beat the base: ARC/HS gain, but BoolQ collapses (65 -> 47, the yes/no
format is never trained) and MMLU falls (letter format). The HRM-level scores need in-distribution (train-split) SFT.

## Kaggle e2d-sft-q3: same in-distribution recipe from Qwen3-0.6B-Base — big jump
base 37.4/61.8/62.6/72.4/48.4/51.0 = 55.6 (0.60B)
reading 35.0/56.8/59.6/84.0/34.8/48.0; knowledge 58.8/80.6/61.2/65.0/47.0/50.4; common 47.8/66.8/65.4/72.8/44.2/38.6
**soup (0.60B) 53.6/80.2/64.8/80.6/50.2/54.0 = 63.9**; BTX zero-router 63.9; **BTX top-2 (1.12B) 58.2/81.0/65.4/81.6/50.8/47.8 = 64.1**
HRM-Text-1B (1.18B) 44.2/70.0/54.2/86.2/53.8/42.0 = 58.4.
=> the 0.6B soup beats HRM on 4/6 tasks and by 5.5 points on the mean with half the parameters; still behind on BoolQ
(80.6 vs 86.2; the reading expert alone 84.0) and MMLU (50.2 vs 53.8; base 48.4). Next (e2d-sft-q3b, reuses these
experts): task-arithmetic merges (lam 0.5/0.75/1.0, reading-weighted), a longer BoolQ expert (3000 steps), an MMLU expert
(mmlu_aux + MMLU validation/dev, lr 5e-6), 4-expert merges and BTX with the new reading expert.
Note: MMLU at --limit 500 covers only the first subjects of the test split (same protocol for HRM).

## Review feedback absorbed (Dec 8; external mock review: ~2.5/5, borderline for top-tier main track, workshop-ready)
Main criticisms: tiny scale / byte-level single-domain corpus; single seeds, no CIs; "degree law" presented as universal;
paper too dense; when composition wins must be the central condition; reproducibility.
Done: (1) "law" -> "empirical rule" throughout (title: "an Empirical Degree Rule"); (2) Table tab:when (equal-FLOP
joint MoE / BTX / E2D / single across regimes) in all three papers; (3) REPRODUCE.md (tests pass: 5/5); (4) Kaggle
s105/s106 = seeds 1-2 of the core d=32 K=8 table (MoE, BTX, single, E2D) -> mean +- sd. Next: degree-rule check on a
second corpus (TeX) with fresh pre-registered graphs; realistic-scale run (BPE tokenizer, FineWeb-Edu) once GPU quota
resets; tighten the paper around the "when composition pays" message.

## Kaggle e2d-q3ta-a/b: task-arithmetic merges of the Qwen3-0.6B experts (CPU, 0.60B each)
theta = base + lam * sum_i tau_i (ARC-C n / ARC-E / WG / BoolQ / MMLU / HS n; mean):
lam 1/3 (soup) 53.6/80.2/64.8/80.6/50.2/54.0 = 63.9; **lam 0.5: 58.4/81.4/66.0/83.4/49.2/52.2 = 65.1**;
lam 0.75: 59.6/80.8/65.2/83.2/45.8/47.2 = 63.6; lam 1.0: 57.0/78.2/62.2/82.0/39.4/43.8 = 60.4;
reading-weighted [1, .5, .5]: 50.6/73.0/63.8/83.4/42.6/51.8 = 60.9.
=> best mean 65.1 at lam 0.5 (+1.2 over the soup, a 0.6B model beating the 1.12B BTX 64.1), BoolQ up to 83.4, but MMLU
falls monotonically with lam (50.2 -> 39.4) and HellaSwag too: the task vectors carry interference on MMLU. Still short
of HRM on BoolQ (86.2) and MMLU (53.8). Next (CPU): Qwen3-0.6B post-trained model itself and its task vector added
(e2d-q3ta-c); lam 0.4 and knowledge-damped [.5,.3,.5] (e2d-q3ta-d). GPU (after quota reset): MMLU expert, longer BoolQ.

## Kaggle s105/s106: seeds 1-2 of the core d=32 K=8 equal-FLOP table — joint lead holds but HALVES
seed 0/1/2: MoE joint 1.762/1.785/1.768 = **1.772 +- 0.012**; BTX 1.816/1.789/1.788 = **1.798 +- 0.016**;
single 2.102/2.112/2.099 = 2.104 +- 0.007; E2D hier (frozen IO) 2.198/2.166/2.186 = 2.183 +- 0.016.
Paired BTX-MoE gap 0.054 / 0.004 / 0.020 = 0.026 +- 0.025: same sign every seed, but seed 0 overstated it 2x.
Ordering MoE < BTX < single < E2D is stable. Papers: Table tab:when first row now mean +- sd; "costs 0.05" -> 0.026.

## PRE-REGISTERED (Dec 8, before running): degree rule on a second corpus (TeX, 52 MB, Kaggle s107/s108)
Same K=8 d=32 T=1500 H=600 regular wirings as Stage 30 (CPython). Rule: remaining gap fraction
r(d) = (bpb_d - bpb_all)/(bpb_0 - bpb_all) depends only on in/out degree d. CPython values (to be reproduced on TeX):
r(1 cycle) = 0.48, r(2 ring) = 0.27, r(3 hypercube) = 0.17, r(4 circ2) = 0.10, r(6 circ3) = 0.005.
Prediction: on TeX each r(d) within +-0.08 of these, and monotone in d. Falsified if any |dr| > 0.08 or non-monotone.

## RESULT of the pre-registered TeX degree-rule test (Kaggle s107/s108) — quantitative prediction FAILED, form holds
TeX K=8 d=32: ens 3.072; none 2.917; cycle 2.646; ring 2.535; hypercube 2.442; circ2 2.377; circ3 2.289; all 2.258.
r(d) = 0.588 / 0.420 / 0.279 / 0.180 / 0.047 for d = 1/2/3/4/6 vs predicted .48/.27/.17/.10/.005: FAIL at d=1,2,3
(+0.11, +0.15, +0.11), pass at d=4,6. Monotone: yes. Fitted rate: TeX ~e^{-0.45 d} (per-d estimates .53/.43/.43/.43/.51)
vs CPython e^{-0.53..0.65 d}. => exponential-in-degree form and saturation near K/2 replicate; the constant is
corpus-dependent. Papers updated to say so.

## Kaggle e2d-q3ta-c/d (HRM direction, CPU) — no gain over lam 0.5
Qwen3-0.6B post-trained alone 32.8/60.8/55.8/64.4/34.8/47.8 = 49.4 (weak under log-likelihood scoring).
ta0.5 + post-trained vector 57.2/82.0/64.8/83.0/47.8/53.6 = 64.7; ta0.4 55.8/80.0/65.4/81.6/50.2/52.0 = 64.2;
knowledge-damped [.5,.3,.5] 53.2/79.6/66.6/82.2/49.0/52.2 = 63.8. Best stays ta0.5 = 65.1. MMLU tops out at ~50
by merging; needs a GPU-trained MMLU expert (e2d-sft-q3b, after the quota reset).

## Kaggle s109/s110: core equal-FLOP table on TeX (52 MB, ~2 epochs for the joint run) — ordering replicates
d=32 K=8: joint MoE **2.098**, BTX 2.194, single 2.433, E2D hier (frozen IO) 2.599. Same order as CPython
(1.772 / 1.798 / 2.104 / 2.183); the joint lead over BTX is larger (0.096 vs 0.026), consistent with the repetition
story (little repetition -> joint training wins more). Added as a row of tab:when.

## Kaggle s111/s112: seed 1 of the d=64 K=8 tie — still a tie
joint MoE 1.596 / 1.573 = 1.585 +- 0.016; BTX@x40 (shared IO) 1.588 / 1.576 = 1.582 +- 0.008; paired BTX-MoE -0.008 / +0.003.
At d=64 independent training + upcycling matches joint training (vs a consistent joint lead of 0.026 at d=32).

## NEW DIRECTION (Dec 9): better communication between the small models — DiLoCo-style outer optimizer
Plain weight averaging of the shared (non-FFN) weights during phase A did not help (R=4/16/64: 1.848/1.825/1.848 vs
1.816 without communication). DiLoCo (Douillard et al. 2023) instead applies the averaged worker DELTA with an outer
Nesterov optimizer (lr 0.7, momentum 0.9), which is known to approach synchronous training with rare communication.
Implemented as --outer_lr/--outer_mom on top of --sync (first round = plain average; FFNs stay private, then BTX).
Kaggle s115: R=16 and R=4. Question: does good communication close the 0.026 gap between independent experts + BTX
(1.798) and the jointly trained MoE (1.772)?

## Literature scan (Dec 9, Hugging Face Papers / ex-PwC) — what to absorb
- 2611.04108 CUSD "Separating Common and Unique Directions for Model Merging": task vectors = low-dispersion common bulk
  + high-energy task-specific tail; merge the common part, keep unique residuals. Relevant to our MMLU interference
  under task arithmetic (MMLU falls 50.2 -> 39.4 as lam grows). -> tried first via the established data-free
  interference-aware merges TSV-M (orthogonalised task singular vectors) and TIES (Kaggle e2d-q3m-a, CPU).
- 2604.18473 BAR "Train Separately, Merge Together" (7B): independent domain experts (own SFT/RL) + MoE router, linear
  update cost - the same recipe as our HRM line; cite in related work.
- 2606.01717 MERIT: split an instruction mixture along gradient-conflict PCA axes, train parts independently, merge once;
  merging = curvature-weighted variance reduction. -> for the next GPU round: choose expert data splits by gradient
  conflict instead of by task family.
- 2506.10911 NoLoCo: no all-reduce; replicas average with a random partner (gossip) + outer momentum. Connects our
  topology/degree findings to communication during training -> next communication experiment after s115 (DiLoCo).
- 2505.23725 MuLoCo: Muon as inner optimizer makes DiLoCo pseudo-gradients better as K grows.
- 2612.03136 SPAR: router-free competition yields more specialised experts than jointly routed MoE.

## Kaggle s113/s114: seed 1 of d=64 K=16 — composition still ahead, by less
joint MoE@20% 1.586 / 1.576 = 1.581 +- 0.007 (curve flat: 1.583 -> 1.576 over the last 4 evals); BTX@x60 1.562 / 1.577 =
1.570 +- 0.011; E2D 1.559 / 1.567 = 1.563 +- 0.006. E2D - MoE = -0.018 (was -0.027 on seed 0). Papers updated.

## Kaggle s115: DiLoCo outer optimizer during phase A (d=32 K=8, then BTX@x64) — NEGATIVE vs no communication
R=16: ens 3.180, BTX init 3.48, **BTX 1.816**; R=4: ens 3.218, init 3.62, **BTX 1.839**.
vs plain averaging 1.825 / 1.848 (DiLoCo +0.009 better), no communication 1.798 +- 0.016 (3 seeds), joint MoE 1.772.
DiLoCo keeps more ensemble diversity than plain averaging (3.18 vs 3.24) but still does not beat no communication.
With co-distillation (Stage 77, negative) this makes three communication channels (weights averaged, weights with an
outer optimizer, logits) that do not help at this scale: consistent with the batch-size reading (workers buy batch,
not steps). Not pursuing gossip (NoLoCo) here - the same argument predicts the same outcome at d=32; revisit at scale.

### HRM line: interference-aware merges (e2d-q3m-a, CPU, Dec 9)
TIES (k=0.2, lam 1.0): 57.4 / 82.0 / 65.6 / 83.6 / 49.0 / 50.0 = 64.6. TSV-M: 59.2 / 81.4 / 65.6 / 83.6 / 49.2 / 48.0 = 64.5.
Both below task arithmetic lam=0.5 (65.1) and no MMLU gain. Diagnosis: no expert beats the base on MMLU (48.4), so the
merge cap is ~50; BoolQ/MMLU need new knowledge (MMLU expert, continual pre-training), not a better merge rule.
Next: e2d-sft-q3b (BoolQ 3000-step expert + MMLU expert) when the Kaggle GPU quota resets (~Dec 12).

### Literature: Theta (Weight Space Labs, Dec 8 2026; weightspacelabs.ai/theta)
3B transformer VAE over weights: each neuron's incoming weights cut into 256-weight tokens, [row,col] sinusoids +
LAPE (text embedding of tensor name+shape) as position, 128-d latent per token (2x compression), AdaLN text
conditioning, trained on 50k curated HF models. Reconstruction is lossy (ResNet-50 76.3 -> 60.4, 67.4 after 10 latent
refinement steps), so decoding a Qwen3 merge through it would cost far more MMLU than we need to gain: not usable as a
merge operator for the HRM line. What we take:
1. "Latent refinement": a few gradient steps in a low-dimensional space recover most of the loss. Our analogue is to
   learn the merge coefficients themselves (per layer x per expert lambda, ~84 scalars for 28 layers x 3 experts) on
   held-out train data instead of one global lambda (AdaMerging-style). Next HRM experiment once a GPU is available.
2. Weights as a modality / model atlas: embedding HF fine-tunes of the same base to retrieve extra task vectors
   (e.g. knowledge experts for MMLU) is a retrieval idea worth keeping, but our earlier public-member composition failed.
3. Neuron-as-token tokenisation matches E2D's neuron-level block layout; they learn permutation symmetry implicitly,
   which our exact merge never needs (block-diagonal, no alignment).
Also: one-page project site for E2D in docs/site/index.html (published as a private artifact).

### HRM line: MMLU on a random sample over all 57 subjects (e2d-mmlu-s, CPU, Dec 10)
--limit 500 takes the first 500 test items (abstract algebra, anatomy, astronomy, business ethics). On a seed-0 random
2000-item sample, task arithmetic lam=0.5 scores 50.3 (vs 49.2 on the first 500). HRM-Text-1B did not finish 2000 items
in the remaining ~10 h on CPU (prefix-LM scoring is slow), so the kernel hit the 12 h limit. Follow-ups pushed:
e2d-mmlu-h (HRM, first 500 of the same shuffle) and e2d-mmlu-q (ta0.5 and base on 500; base on 2000) for a paired
comparison.

### HRM line: paired random-sample MMLU (e2d-mmlu-h, e2d-mmlu-q, CPU, Dec 10)
First 500 of the seed-0 shuffle (all subjects): HRM-Text-1B 54.4, Qwen3-0.6B-Base 55.0, ta0.5 52.8. Base on 2000: 52.2
(ta0.5 50.3). So the base already ties HRM on MMLU and the fine-tuned task vectors cost ~2 points: the MMLU problem is
forgetting, not missing knowledge (on the first-4-subject protocol the merge looked slightly above the base, 49.2 vs 48.4).
Next (pushed): e2d-q3k-a/b, task arithmetic with parts kept at the base (ta_keep regex): all MLPs, all attention,
middle-layer MLPs (8-19), lower-layer MLPs (0-13); protocol R. Colab run (user): knowledge expert 1500 steps in 83 min,
common 71 min on a T4; the 3000-step reading expert (~2.7 h) is close to the notebook's 3 h cap.

### HRM line: partial task arithmetic (e2d-q3k-a/b, CPU, Dec 11) — protocol R
Protocol R: ARC-C norm / ARC-E / WG / BoolQ limit 500, MMLU random 500 (seed 0), HS norm. HRM: 44.2/70.0/54.2/86.2/54.4/42.0.
ta0.5 (all params)          58.4 / 81.4 / 66.0 / 83.4 / 52.8 / 52.2  mean 65.7  4/6
keep_mlp (base MLPs)        47.8 / 77.2 / 63.4 / 78.6 / 55.0 / 53.0  mean 62.5  5/6
keep_attn (base attention)  50.0 / 80.6 / 63.6 / 81.2 / 52.4 / 54.2  mean 63.7  4/6
keep_midmlp (MLP 8-19)      52.4 / 79.0 / 64.4 / 80.6 / 54.2 / 52.0  mean 63.8  4/6 (MMLU tie)
keep_lowmlp (MLP 0-13)      55.2 / 80.6 / 64.6 / 78.4 / 53.8 / 51.0  mean 63.9  4/6
Reading: the MLP task vectors cause the MMLU forgetting (knowledge lives in MLPs); attention vectors carry most of the
format gains. keep_mlp is the first model ahead of HRM on 5/6 tasks under one protocol (0.6B). BoolQ is the last blocker
and also needs the reading expert's MLP. Next (pushed): e2d-q3k-c/d with a separate MLP lam (lam_mlp): reading-only MLP
vector, reading attention at lam 1.0, attention at 0.75.

### Standing directives (user, Dec 11)
- Keep researching; scan HF Papers (Papers with Code now redirects there; the HF API needs no connector) for ideas.
- Venues: see docs/VENUES.md.
- Once a model beats HRM-Text-1B on all six tasks, switch the comparison to models under 10B.
- Real code and real evals only.
- Subagents: strongest model plans, best coding model writes code, a cheaper model runs checks.
- When good enough: prepare a Hugging Face release with a polished model card (style of FINAL-Bench/Darwin-180B-RSI),
  show it to the user and ask before publishing. The HF token saved on this environment currently returns 401.
- Keep docs/live.json and this log current (6-hourly summaries are built from them).
Ideas from the scan: Localize-and-Stitch (2408.13656) and TALL masks (2405.07813): task information is sparse, so a
sparse MLP task vector may give BoolQ without the MMLU forgetting -> e2d-q3k-e (reading MLP vector, top 10% / 30%).
LoKI (2505.22120) for low-damage knowledge implanting is the follow-up if MMLU still drops.

### Hugging Face connector (Dec 11)
Connected as the user's HF account via OAuth (scopes include write-repos and jobs; expires after ~8 h, reconnect from
claude.ai connectors when needed; account is not PRO, so HF Jobs GPU time is billed: ask before using it).
Model-card style reference (FINAL-Bench/Darwin-180B-RSI): YAML front matter with a full `model-index` (task, dataset id,
split, metric name stating the protocol, verified: false), badge row, headline comparison table vs named baselines,
<details> sections for long tables, explicit "Source:" lines. Note: Darwin kept its parent's expert (MLP) layers and
rebuilt only attention/shared layers, the same split our keep_mlp result points to (MLPs hold knowledge).

### Literature absorbed (Dec 11 digest; abstracts read on HF Papers)
- 2612.09279 Fisher-weighted Riemannian merging for OFT: diag empirical Fisher of the next-token loss replaces the Hessian
  in the merge stationarity conditions; diagonal Fisher merging is best on average (Llama 3.1 8B, Qwen 2.5 3B, 24 OFT
  fine-tunes). Our experts are full fine-tunes (Euclidean), so we use the Euclidean diag-Fisher rule, with one twist:
  the base is a member whose Fisher is measured on knowledge data (MMLU aux/val), aimed at the MMLU forgetting.
  Code: task_sft.py --fisher N, build_btx(merge="fisher", fishers, fisher_base, fisher_wb, fisher_s); identity check
  (expert = base) gives max diff 0.0. Kernel e2d-q3f prepared (waits for a CPU slot).
- 2612.11879 task-vector reuse along pre-training trajectories (continued SFT from a transferred vector reaches full SFT
  at ~22% compute): relevant if we move to a newer base (e.g. Qwen3 1.7B): transfer our 0.6B-trained recipe is not
  possible across sizes, but within one family's checkpoints it would cut expert cost. Logged, not run.
- 2612.12838 RSI-Exam and 2612.10395 AutoResearch Arena: improvements must be scored on hidden inputs; audits found
  unsupported claims. Adopted: evaluate.py --offset; configs are chosen on the VISIBLE split (items 0-499) and the final
  claim is re-measured on the HIDDEN split (items 500-999; MMLU = items 500-999 of the seed-0 shuffle). Every result so
  far (keep_mlp 5/6 etc.) is visible-split and must be confirmed on hidden before any claim of a win.

### HRM line: BoolQ attempts (e2d-q3k-c/e, CPU, Dec 11) — VISIBLE split, protocol R
mlp_read05 (reading MLP vector 0.5)         47.4 / 76.6 / 62.6 / 82.2 / 53.6 / 52.8  4/6
attn_r1_keepmlp (reading attn 1.0)          46.0 / 75.2 / 63.0 / 82.0 / 53.4 / 51.0  4/6
mlp_read_top10 (sparse reading MLP, 10%)    47.2 / 76.8 / 63.0 / 82.2 / 53.6 / 52.2  4/6
mlp_read_top30 (sparse reading MLP, 30%)    46.2 / 74.8 / 61.8 / 82.8 / 53.4 / 51.0  4/6
BoolQ saturates at ~82-83 whichever way the reading vector enters, and every BoolQ gain costs ~1.4 MMLU points, even a
10%-sparse MLP vector. The reading expert alone scores 84.0, so no merge of these experts can pass 86.2: BoolQ needs a
stronger expert (user's Colab 3000-step expert / e2d-sft-q3b on GPU, Dec 12), not a better merge. keep_mlp stays the
visible-split best (5/6). Pushed: e2d-q3f (Fisher merge), e2d-hid-a (HRM on the hidden split); e2d-hid-b (keep_mlp +
base, hidden) waits for a CPU slot.

### e2d-q3k-d (visible, protocol R, Dec 11)
attn_r1_mlp_read05   44.8 / 72.2 / 62.0 / 82.2 / 51.4 / 49.8  4/6
attn075_keepmlp      52.6 / 79.0 / 62.6 / 80.6 / 52.8 / 52.2  4/6
Raising attention lam (0.75, or 1.0 for the reading expert) also costs MMLU (52.8, 51.4), so attention vectors are not
free either: lam 0.5 on attention with base MLPs (keep_mlp) remains the visible-split optimum. BoolQ stays <= 82-83.
e2d-hid-b (keep_mlp + base on the hidden split) pushed.

### Fisher merge (e2d-q3f, visible) and first hidden-split results (e2d-hid-b), Dec 11
Visible, protocol R (ARC-C n / ARC-E / WG / BoolQ / MMLU / HS n):
fisher_nobase (experts only)       54.6 / 81.4 / 65.8 / 82.6 / 52.0 / 47.0  4/6
fisher_base (base as member, wb=1) 52.2 / 79.2 / 64.0 / 80.4 / 53.8 / 48.4  4/6
fisher_base_s2                     62.6 / 79.4 / 64.8 / 83.0 / 52.8 / 36.2  3/6 (best ARC-C so far, HS collapses)
The base's knowledge Fisher pulls MMLU up (52.0 -> 53.8) but less than simply keeping the base MLPs (55.0); Fisher
merging does not beat keep_mlp here.
HIDDEN split (items 500-999):
keep_mlp   49.6 / 76.6 / 61.2 / 75.4 / 48.0 / 51.0
base       38.0 / 65.2 / 57.4 / 67.6 / 50.0 / 48.6
On hidden items keep_mlp is 2 points BELOW the base on MMLU (visible: tie at 55.0), so part of the visible MMLU parity
was selection on the visible set (difference within ~1 SE of 500 items, but in the wrong direction). Hidden MMLU is
harder for both (base 55.0 -> 50.0). HRM-Text-1B on the hidden split is still running (e2d-hid-a); the 5/6 claim waits for it.

### Hidden split: HRM-Text-1B (e2d-hid-a, timed out before HellaSwag), Dec 11
HRM hidden: ARC-C n 46.6 / ARC-E 67.2 / WG 52.6 / BoolQ 86.0 / MMLU 54.8 / HS pending (e2d-hid-c).
keep_mlp hidden: 49.6 / 76.6 / 61.2 / 75.4 / 48.0 / 51.0 -> ahead on ARC-C, ARC-E, WG; behind on BoolQ (-10.6) and MMLU
(-6.8); HS likely ahead (HRM visible 42.0). So 3-4/6 on hidden, not 5/6.
Correction: on the hidden MMLU items the base scores 50.0 vs HRM 54.8, so "the base already ties HRM on MMLU" (55.0 vs
54.4 on items 0-499) does not hold. Pooled over 1,000 random MMLU items: HRM 54.6, base 52.5, keep_mlp 51.5. The MMLU
gap is real (~2 points for the base, ~3 for our best merge) and our selection on items 0-499 inflated keep_mlp.

### Hidden split complete (e2d-hid-c: HRM HellaSwag norm 42.2), Dec 12
HIDDEN (items 500-999), ARC-C n / ARC-E / WG / BoolQ / MMLU / HS n:
HRM-Text-1B  46.6 / 67.2 / 52.6 / 86.0 / 54.8 / 42.2   mean 58.2
keep_mlp     49.6 / 76.6 / 61.2 / 75.4 / 48.0 / 51.0   mean 60.3   4/6 (ahead: ARC-C, ARC-E, WG, HS)
base         38.0 / 65.2 / 57.4 / 67.6 / 50.0 / 48.6   mean 54.5   2/6
The reportable claim: a 0.6B merge of task experts leads HRM-Text-1B on 4 of 6 tasks and on the mean (+2.1) on held-out
items; BoolQ (-10.6) and MMLU (-6.8) remain. Under 1.18B there is no larger Qwen3 base (next is 1.7B), so MMLU must come
from knowledge added to the 0.6B (MMLU-style expert / continued pre-training) rather than a bigger base.

### GPU run e2d-sft-q3b (Dec 12) — VISIBLE split, protocol R
x_reading2 (BoolQ expert, 3000 steps)  36.2 / 51.8 / 51.6 / 82.2 / 23.6 / 47.8   (1500-step expert: BoolQ 84.0)
x_mmlu (MMLU aux+val expert, lr 5e-6)  44.2 / 71.2 / 60.2 / 71.6 / 52.8 / 51.2   (below the base's 55.0 MMLU)
km_gpu (keep_mlp, GPU re-run)          47.8 / 77.2 / 63.6 / 78.6 / 55.2 / 53.0   (CPU 55.0: consistent)
km_r2 (keep_mlp, new reading expert)   47.6 / 77.0 / 64.6 / 76.8 / 54.6 / 54.2   5/6
km_r2_mlpread                          46.2 / 75.0 / 63.6 / 81.0 / 54.4 / 52.2   4/6
km4_mmlumlp (+ MMLU expert MLP 0.5)    50.0 / 78.4 / 63.6 / 77.4 / 52.6 / 51.4   4/6
ta4_05 (4 experts)                     57.4 / 79.8 / 63.8 / 80.2 / 52.8 / 53.0   4/6
btx2 (BTX top-2, new reading expert)   58.4 / 81.2 / 64.8 / 80.8 / 53.4 / 49.2   4/6, mean 64.6
Longer BoolQ training does not raise BoolQ (82.2) and destroys everything else; MMLU-style training does not add
knowledge. Both blockers are limits of the 0.6B base at this fine-tuning budget, not of the merge.
Next: a stronger base under 1.18B. Qwen3.5-0.8B-Base loads as Qwen3_5ForCausalLM, 752M text parameters (hybrid
linear/full attention, same .mlp. naming); kernel e2d-q35: base eval + three experts + merges (keep_mlp, ta0.5).

### e2d-q35 (GPU, Dec 12): Qwen3.5-0.8B-Base
Base, visible R: 40.2 / 67.8 / 61.2 / 70.2 / 52.6 / 53.6 (Qwen3-0.6B-Base: 37.4 / 61.8 / 62.6 / 72.4 / 55.0 / 51.0).
No MMLU or BoolQ advantage, so it does not address the blockers. Expert training hit CUDA OOM on a T4 (752M params with a
248k vocabulary, fp32 AdamW); not retried given the base result. Next candidate under 1.18B: LFM2.5-1.2B-Base (1.17B,
e2d-lfm-base, CPU). granite-4.0-1b-base is 1.6B and gemma-3-1b-pt is gated, so neither is used.

### LFM2.5-1.2B-Base (e2d-lfm-base, CPU, Dec 12) — VISIBLE, protocol R
LFM2.5-1.2B-Base (1.17B): 49.2 / 77.4 / 57.6 / 72.8 / 56.8 / 52.6. The BASE alone leads HRM-Text-1B on 5/6 visible tasks
(MMLU 56.8 > 54.4); only BoolQ (72.8 vs 86.2) is behind. With Qwen3 a reading expert added ~12 BoolQ points, so a
BoolQ expert on this base is the most direct route to 6/6. Note: under 1.18B but only by 10M, so a "fewer parameters"
claim is thin; the claim would be about composition closing the last gap.
Code: task_sft.py --lora R (peft LoRA on all linear layers, merged into full weights at save; smoke-tested, 310 tensors,
no lora keys); MLP handling in hf_btx accepts LFM's feed_forward. Kernel e2d-lfm (GPU): reading/knowledge/common LoRA
experts and merges.

### e2d-lfm (GPU, LoRA r64 experts on LFM2.5-1.2B-Base) + base hidden (Dec 13) — protocol R
VISIBLE (ARC-C n / ARC-E / WG / BoolQ / MMLU / HS n); HRM 44.2/70.0/54.2/86.2/54.4/42.0:
lfm_x_reading (reading LoRA alone)       51.8 / 78.2 / 60.4 / 83.8 / 41.8 / 53.6  4/6
lfm_read05 (base + 0.5 reading)          54.8 / 78.4 / 61.0 / 84.2 / 55.8 / 52.6  5/6
lfm_read10_keepff                        53.8 / 77.0 / 61.4 / 83.0 / 54.2 / 52.4  4/6
lfm_ta05 (three experts, lam 0.5)        67.2 / 87.6 / 67.0 / 82.6 / 58.2 / 58.8  5/6, mean 70.2
lfm_keepff                               60.0 / 84.2 / 64.8 / 82.8 / 59.2 / 56.6  5/6
lfm_r1_rest05                            65.4 / 85.8 / 66.8 / 83.0 / 55.0 / 59.4  5/6
HIDDEN: LFM2.5 base 51.4 / 76.8 / 60.0 / 71.2 / 52.4 / 50.4 (HRM hidden 46.6/67.2/52.6/86.0/54.8/42.2): base 4/6.
On LFM the full task arithmetic (lam 0.5) costs no MMLU (58.2 vs base 56.8): unlike Qwen3, no forgetting. BoolQ again
stalls at ~84 for the reading expert (only 1.4% of BoolQ inputs exceed the 384-token training context, so truncation is
not the cause). Next: e2d-lfm2 (GPU) = soup of three reading LoRAs (seeds 0,1,2) and merges with it; e2d-lfm-hid2 (CPU)
= lfm_ta05 on the hidden split.

### HIDDEN-SPLIT 6/6 (e2d-lfm-hid2, Dec 13) — with caveats
lfm_ta05 (LFM2.5-1.2B-Base + three LoRA task experts, task arithmetic lam 0.5; 1.17B params), HIDDEN items 500-999:
  67.8 / 86.8 / 66.4 / 86.4 / 55.4 / 58.0   mean 70.1
HRM-Text-1B (1.18B), same items:
  46.6 / 67.2 / 52.6 / 86.0 / 54.8 / 42.2   mean 58.2
Ahead on all six held-out tasks; the configuration was chosen on items 0-499 (where it led 5/6, BoolQ 82.6).
Caveats: BoolQ +0.4 and MMLU +0.6 are within one standard error (1.5 and 2.2 points at n=500); pooled over items 0-999
BoolQ is 84.5 vs 86.1 (behind) and MMLU 56.8 vs 54.6 (ahead). The parameter margin is 10M (1.17B vs 1.18B). Most of the
strength comes from the LFM2.5 base (base alone hidden 51.4/76.8/60.0/71.2/52.4/50.4, 4/6); composition adds BoolQ +15.2,
ARC-C +16.4, ARC-E +10.0, WG +6.4, MMLU +3.0, HS +7.6 on hidden items. Experts saw the benchmarks' training splits.
e2d-lfm2: second reading LoRA (seed 1) alone BoolQ 85.0 (seed 0: 83.8); lfm_s1_ta05 visible 66.2/87.6/68.4/83.4/57.0/58.8.
Reading soups were killed (host RAM: five 1.17B fp32 models per merge, two merges in parallel).
Confirmation run pushed: e2d-confirm (GPU), HRM and lfm_ta05 on a third untouched split (items 1000-1999).

### Third split (e2d-confirm, GPU, items 1000-1999) — the 6/6 does not hold
HRM-Text-1B  50.0 / 70.7 / 52.1 / 86.1 / 57.1 / 40.1   (ARC-C 172 items, WG 267, others 1000)
lfm_ta05     65.1 / 88.5 / 72.7 / 84.4 / 58.9 / 55.7   5/6
Pooled over items 0-1999 (n-weighted): BoolQ 84.5 vs 86.1 (-1.6, about 1.5 SE: a real deficit); MMLU 57.9 vs 55.9 (+2.0);
ARC-C, ARC-E, WG, HS ahead by 10-20 points on every split. The hidden-split 6/6 was a noise-level win on BoolQ; the
robust result is 5/6 with BoolQ behind. Correction sent to the user.
Next: reading-expert soup (seeds 0-2; single LoRA reading experts score 83.8 and 85.0 alone) merged in bf16 to fit host
RAM, evaluated on items 0-499 (selection) and 1000-1999 (confirmation).

### Reading-expert soup on LFM2.5 (e2d-lfm3, GPU, Dec 13-14)
readsoup (seeds 0-2) alone, visible   51.6 / 78.6 / 61.0 / 83.8 / 45.0 / 54.4
soup_ta05 visible                     66.8 / 87.6 / 67.6 / 83.6 / 57.8 / 58.8   5/6
soup_ta05 split3 (1000-1999)          66.3 / 88.9 / 71.5 / 85.5 / 58.7 / 56.1   5/6 (HRM BoolQ 86.1)
soup_r1 visible                       63.2 / 85.6 / 67.6 / 83.4 / 56.0 / 60.6   5/6
soup_r1 split3                        66.3 / 86.3 / 71.9 / 85.6 / 54.3 / 58.1   4/6
The soup adds ~1 BoolQ point to the merge (split3 84.4 -> 85.5) but stays below HRM (86.1); a larger reading weight
costs MMLU. BoolQ remains the single gap (~0.6-2.6 points). Remaining lever: a stronger BoolQ expert (full fine-tune of
the 1.17B model with a memory-light optimizer instead of LoRA r64), when the Kaggle GPU quota resets (Dec 19).
Draft model card for the current candidate (5/6) in docs/model_card_draft.md (not published).

### Standing directive: CPU pilot gate before GPU (user, Dec 14)
GPU quota is to be saved for the coming weeks. Every new method is first trained at a small budget on CPU next to the
current method (same steps, same data) and scored on the task it targets (scripts/kaggle/make_pilot_kernel.py). It goes
to GPU only if it beats the current method in the pilot, or if the estimated chance that it improves at full budget is
>= 0.7 (state the estimate and why in this log).
First pilot: e2d-pilot-boolq, LFM2.5-1.2B, reading group, 200 steps x bs 4 on CPU: LoRA r64 (current) vs full fine-tune
with Adafactor (lr 1e-5); BoolQ on 300 items. Gate: full-FT >= LoRA + 1 point -> GPU full-FT BoolQ expert.
Second pilot (data): e2d-pilot-boolq-np, LoRA r64, 200 steps x bs 4 on CPU: BoolQ train only vs BoolQ train + BoolQ
natural perturbations (tasksource/boolq-natural-perturbations TRAIN split, 9.7K questions on BoolQ train passages;
checked: 0 passages and 0 questions shared with BoolQ validation). Gate: +1 BoolQ point -> use the data in the GPU expert.

### Duet patch applied (Dec 14): routed task vectors + held-out early stopping
From the Claude Duet thread (user-approved; 7 parts, md5 and sha256 verified, read in full before applying):
- e2d/routed.py + scripts/gpu/build_routed.py: the shared model stays intact; each expert's task vector is a rank-r SVD
  on every Linear in the layers; a logistic router on the mean mid-layer hidden state (train splits only) picks one
  expert or none per sequence. Checked here on a tiny random Qwen3: rank 0 + router fixed on expert 0 reproduces the
  expert (max logit diff 1.9e-4, fp16 deltas), shared model untouched (0.0); rank 4 keeps 34% of ||tau||^2.
- task_sft.py --holdout N --eval_every K: keeps the best step on held-out TRAIN items (early stopping).
- mixture(seed != 0) now also reshuffles each task's examples (the LFM seed-1/2 reading LoRAs used the old behaviour).
- scripts/kaggle/make_q3c_kernel.py (GPU, Qwen3 experts): NOT pushed, per the CPU pilot gate.
Gate estimate for routing: a routed model sends BoolQ to the reading expert, so its BoolQ is capped by that expert alone
(Qwen3 84.0; LFM 83.8 / 85.0), below HRM's 86.1. Chance of a robust 6/6 from routing alone: ~0.05 (Qwen3), ~0.15 (LFM),
below the 0.7 bar, so no GPU run. Routing becomes worth a CPU pilot once a reading expert beats 86 on its own; the
held-out early stopping goes into the next BoolQ expert run (GPU only if the current CPU pilots pass).

### CPU pilots for BoolQ (Dec 14) — both FAIL the gate, no GPU used
e2d-pilot-boolq (LFM2.5-1.2B, reading, 200 steps x bs4): LoRA r64 79.3 vs full fine-tune Adafactor lr 1e-5 74.3 (-5.0).
e2d-pilot-boolq-np: LoRA BoolQ 82.0 vs LoRA BoolQ + natural perturbations 81.3 (-0.7).
Noise: the same LoRA config gave 79.3 and 82.0 in the two kernels (CPU non-determinism / thread order), i.e. about +-2
points at 300 items; future pilots should score >= 1,000 items. CPU speed: LoRA ~42 s/step, full FT ~67 s/step (bs 4).
Budget constraint: LFM2.5 is 1.17B, 10M under the 1.18B bar, so any method that adds parameters (routing, extra
experts at inference) is ruled out; only static merges of the same size remain.
Next CPU pilot: layer-wise learned task arithmetic (scripts/gpu/ada_merge.py): lam[layer, expert] (48 + 3 scalars)
fitted on data no expert trained on (boolq_np, ARC validation, MMLU validation/dev) plus WinoGrande/HellaSwag train
tails; no extra parameters. Estimate of lifting pooled BoolQ above HRM without losing another task: ~0.3, but it runs
entirely on CPU (no GPU needed for fitting or evaluation).

### AdaMerging pilot (e2d-ada, CPU, Dec 14) — NEGATIVE
ada_vis (layer-wise lam, fitted on boolq_np / ARC val / MMLU val / WG+HS train tails, 60 steps x bs6):
  68.2 / 89.0 / 67.0 / 80.0 / 58.2 / 51.2   vs lfm_ta05 67.2 / 87.6 / 67.0 / 82.6 / 58.2 / 58.8
BoolQ -2.6, HellaSwag -7.6, ARC +1.0/+1.4. Learned lam (reading / knowledge / common), per layer:
  [[0.3, 0.46, 0.58], [0.17, 0.22, 0.38], [0.36, 0.3, 0.66], [0.09, 0.19, 0.66], [0.05, 0.22, 0.18], [0.11, 0.14, 0.71], [0.25, 0.42, 0.77], [0.13, 0.21, 0.85], [0.18, 0.32, 0.8], [0.04, 0.81, 0.91], [0.29, 0.59, 0.96], [0.2, 0.76, 0.97], [0.16, 0.76, 0.96], [0.29, 0.79, 0.95], [0.29, 0.64, 0.96], [0.37, 0.5, 0.88], [0.47, 0.47, 0.47]]
The equal-weight objective pushed the reading lam down (0.05-0.36 in early layers): the held-out mix does not reward
BoolQ. Next CPU pilot e2d-ada2: reading soup (seeds 0-2) as the reading expert, only the reading lam learned (knowledge,
common fixed at 0.5), objective boolq_np x3 + ARC val + MMLU val. Estimate of a +1.5 BoolQ gain without losses: ~0.3.

### AdaMerging reading-only (e2d-ada2, CPU, Dec 15) — NEGATIVE; BoolQ line paused
ada_vis: 66.4 / 87.8 / 66.4 / 80.8 / 58.4 / 58.4 vs soup_ta05 visible 66.8 / 87.6 / 67.6 / 83.6 / 57.8 / 58.8.
Learned reading lam per layer: high in the first three layers (0.70-0.76), low in the middle (0.08-0.41). Fitting on
BoolQ natural perturbations does not transfer to BoolQ itself (consistent with pilot 2, where adding the same data did
not help). BoolQ attempts so far, all failing to pass HRM-Text-1B's 86.1 pooled: longer expert (Qwen3), MMLU/BoolQ
experts, sparse/partial/Fisher merges, reading soups (+1), full fine-tune and extra data (CPU pilots), AdaMerging (two
pilots). The BoolQ line is paused; status and options sent to the user.
