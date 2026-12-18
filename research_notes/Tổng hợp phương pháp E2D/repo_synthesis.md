# E2D (Ensemble-to-Dense): methods tried and lessons learned, across all branches of /home/user/seperated_models

Source key. Every citation points to a file in the git repo. Read it with `git show <ref>:<path>`, starting at the line given.
- `RL` = `origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md` (1,502 lines, the most complete log; line numbers `#Lnnn`)
- `HRM` = `origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md`; `TH` = `.../docs/THEORY.md`; `README` = `.../README.md`; `PAPER` = `.../paper/main.tex`; `MCD` = `.../docs/model_card_draft.md`
- `AR:` = files on `origin/autoresearch/e2d-1.2b` (`.auto/prompt.md`, `.auto/log.jsonl`, `.auto/benchmark.md`, `.auto/ideas.md`, `.auto/gpu_queue.md`, `docs/COMPARISON.md`, `docs/MODEL_CARD.md`, `e2d/e2d12b/pipeline.py`)
- `ST:` = files on `origin/autoresearch/e2d-skill-test` (`.auto/prompt.md`, `.auto/rounds.out`, `.auto/gpu_queue.md`, `.auto/measure.sh`)
- `CL` = `origin/claude/project-thread-xtd52c:docs/RESEARCH_LOG.md`
- Commit hashes are cited as `commit <hash>`.

Branch topology (from `git rev-list --left-right --count`): `ccr-930d032e-oleun3` is the main research branch (482 commits). `origin/main` is 155 commits behind it and 5 ahead; the 5 are merge commits of PRs #1, #3, #4, #5 and a Dec 2 merge, "just do it". `autoresearch/e2d-1.2b` and `autoresearch/e2d-skill-test` branch from `main` (b15cffc, Dec 6). `claude/project-thread-xtd52c` forked from ccr on Dec 7 (e279f05) and adds 5 commits.

---

## Q1. What is E2D exactly (merge, connectors/topology, healing, BTX, degree rule), and what are the headline from-scratch results?

### Takeaway
E2D is an exact, function-preserving *width* merge. K independently trained small GPTs become one GPT of width K·d whose output at initialization equals their logit ensemble. Zero-initialized cross-model connectors are then "healed". On byte-level LM at CPU scale it beats a dense model of the merged size at equal FLOPs in every setting tested. Against the stronger controls (a compute-optimal single small model, and a jointly trained MoE with the same architecture as BTX) it wins only in the largest, saturated or data-repeated regime: d=64, K=16, where it edges the joint MoE by 0.018 bpb (two seeds). Topology results reduce to an empirical rule: each neighbour an expert reads halves its remaining error. A low-rank "bus" connector holds the best quality per connector parameter at every K tested from 16 up.

### Cited Findings
**Method definition**
- Exact merge: block-diagonal weights, group-wise RMSNorm, attention heads aligned with groups, LM head = [U1..UK]/K. "Merged logits equal the mean of the experts' logits." Every connector pattern adds terms that are zero at init, so all arrangements start from the same function. Measured max deviation is 1e-7 to 5e-5. The merge works for toy GPTs, unequal widths (`merge_hetero`) and pretrained LLaMA/Qwen2/Qwen3 checkpoints (`e2d/hf_merge.py`, including Qwen3 per-head q/k norms). — [TH §1](git:origin/ccr-930d032e-oleun3:docs/THEORY.md); [README](git:origin/ccr-930d032e-oleun3:README.md)
- Motivation: it continues the gap left by Mixture of Training (MoT, arXiv:2608.13277), which needs a frozen pretrained scaffold of the target size and whose blocks never co-adapt. E2D needs no scaffold. — [RL#L3-6](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L3)
- Healing variants: `heal_cross` (experts frozen, only cross blocks, norms and head train), `heal_full`, `heal_diag` (control: joint fine-tune, cross blocks stay 0), low-rank `heal_lr{r}`/`heal_dlr{r}`, hierarchical `hier`/`hierc`, plus the baselines `grow1` (Net2Net-style growth from one model), `dense_flop` and `dense_H`. — [README](git:origin/ccr-930d032e-oleun3:README.md)
- Proposition 3 (exact-merge monotonicity): cross-entropy is convex in the logits, so L(merge) ≤ mean_g L(group g). The ensemble gain Δ is the Jensen gap of logsumexp, ≈ ½·mean Var_p(ε_g). Measured Δ = 0.075 / 0.073 / 0.077 (K=4 pairs healed 1000/1200/800 steps); Δ ≈ 0.111–0.115 at K=8. Top-level co-training pulls ε_g toward 0 and destroys Δ. — [TH](git:origin/ccr-930d032e-oleun3:docs/THEORY.md); [RL#L721-730](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L721)

**Core flat-E2D results (byte-level CPython stdlib corpus, val bits/byte, lower is better)**
- Stage 1, K=4, d=64, T=1500, H=600: small mean 2.562; ensemble 2.246; dense at equal FLOPs (975 steps) 2.104; heal_full 1.930; **heal_cross 1.923**. — [RL#L8-17](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L8)
- Stage 2 controls: heal_diag 2.020, so cross connections add about 0.1 bpb over a joint fine-tune. Low-rank connectors lr8/lr32 give 2.081/2.018. Dense trained 3000 steps (about 3x E2D's FLOPs) reaches 1.696. — [RL#L22-31](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L22)
- Long heal H=2400: E2D heal_full 1.680 vs dense at equal FLOPs 1.726. Stage 6 (T=6000, H=2400): 1.592 vs 1.637. — [RL#L33-61](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L33)
- K=8, d=32: heal_cross 2.031, heal_diag 2.265, dense_flop 2.211. Connectors are worth 0.23 bpb at K=8 vs 0.10 at K=4. — [RL#L51-52](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L51)
- Low-rank "cheap inference" connectors (dlr) are negative: dlr32 1.980 vs full 1.930 at H=600, and 1.792 vs 1.680 at H=2400. "Full-rank cross blocks are needed." — [RL#L55-58](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L55)
- Crossover vs grow1 (one small model trained K×T steps, then duplicated and healed). Values are E2D / grow1 / dense-FLOP: T=1500 1.923/1.867/2.104; T=3000 1.798/1.793/1.978; T=6000 1.704/1.743/1.819; T=12000 1.643/1.700/1.664. E2D wins once small models saturate, and it uses 4x less wall-clock. — [RL#L79-83](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L79)
- Width 512 (K=4, d=128, ~13M params). At T=3k: E2D 1.620 vs best dense 1.864, but grow1 1.559 wins. At T=12k: E2D **1.502**, grow1 1.517, single 1.528, dense-FLOP 1.562. — [RL#L110-129](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L110)
- The TeX corpus generalizes the result: heal_cross 1.827 vs dense-FLOP 2.010 vs grow1 1.855. — [RL#L99-103](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L99)
- c2f (cross-then-full) is negative: updating the experts' own blocks never helps. Healing LR 1e-3 is best or within 0.004 of the best. — [RL#L95-117](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L95)
- MoT at equal FLOPs (Stage 60, K=4, d=64): ens 2.246 | **E2D heal_cross 1.926** | bus@64 1.964 | dense 2.089 | MoT f=0.5 2.239 | MoT f=0.25 2.272. — [RL#L583-590](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L583)

**Hierarchical schedule ("heal pairs long, merge exactly")**
- K=4, equal FLOPs: hier@1200-0 **1.8926** vs flat heal_cross 1.9197, at half the sequential time. A full top-level heal at lr 1e-3 *damages* the model (1.916 → 1.972). — [RL#L662-678](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L662)
- K=8, d=64: hier@2400-0 **1.7324** vs flat 1.8347. K=16, d=64: hier@4800-0 **1.5867** vs flat 1.8624. The hierarchical advantage grows with K: 0.027 / 0.102 / 0.276. — [RL#L721-730](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L721); [RL#L880-882](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L880)
- A three-level hierarchy is negative (1.7706/1.7791 vs two-level 1.7324). Healing domain-specialised pairs raises Δ 2.6x but loses on the mean. The optimum fraction of own-domain batches during pair healing is 0–50%. — [RL#L696-709](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L696); [RL#L885-889](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L885)
- Pairing in the hierarchy does not matter: neighbour, far or random pairs all land within 0.006. — [RL#L1033-1036](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1033)

**Fixed (frozen) interfaces**
- Freezing each expert's own random token embedding, and optionally the head, during phase A improves merges. At d=64, K=4: hier 1.8926 → 1.8528 (frozen embedding) → **1.8403** (embedding + head). Two-seed mean 1.889 → 1.839. K=16 frozen IO: **1.559** (seed 0) and 1.567 (seed 1), the best number of the project. — [RL#L819-833](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L819); [RL#L914-931](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L914); [RL#L1012-1014](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1012)
- The mechanism is *complementarity*, not readability: ridge R² between experts' hidden states falls from 0.641 (independent) to 0.559 (both frozen), and lower R² goes with better merges. Jointly orthogonal frozen codes are null. — [RL#L845-850](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L845); [RL#L958-964](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L958)
- The fixed-interface gain shrinks with K at equal-FLOP hierarchical healing: d=32: 0.165/0.149/0.105/0.058 for K=4/8/16/32; d=64: 0.053/0.034/0.028. — [RL#L1027-1031](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1027)

**Topology and the degree rule**
- Stage 24, K=8: none 2.452 | chain 2.251 | star 2.156 | ring 2.144 | rand-16 2.169 | hypercube 2.102 | all 2.032. Gains are strongly sublinear in wiring, and structure matters more than edge count. Where to connect depends on expert maturity. — [RL#L151-159](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L151)
- Token routing between experts (2.481) and serial stacking (2.793) are bad. Layer-wise *parallel* cross-connections are what work. — [RL#L160-165](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L160)
- Degree balance: regular 16-edge graphs score 2.149±0.006 vs irregular 2.164±0.011. Once in- and out-degree are balanced, *which* edges are chosen does not matter. — [RL#L179-200](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L179)
- Local additive degree law: gap(A) = (1/K)Σ_i[α e^{-a d_in(i)} + (1-α) e^{-a d_out(i)}], with a = 0.67, α = 0.77, R² = 0.93 on 23 wirings (K=8). Zero-shot R² = 0.95 on the hub run. The spectral gap does not predict healing (ρ = −0.36). Corollary: a d-regular wiring with d = ⌈ln(1/ε)/a⌉ suffices independent of K, so connector cost is O(K·d), not O(K²). — [TH §2](git:origin/ccr-930d032e-oleun3:docs/THEORY.md); [RL#L223-235](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L223)
- Pre-registered tests: the predicted order holds (hypercube < bistar < outheavy < inheavy), law1 out-of-sample MAE 0.024. K=16 ring measured 0.261 vs 0.262 predicted. K=16 families have MAE 0.037. — [RL#L294-310](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L294); [RL#L333-344](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L333)
- On the second corpus (TeX), the pre-registered quantitative prediction **failed** (r(d) = .588/.420/.279/.180/.047 vs predicted .48/.27/.17/.10/.005). The form holds (monotone, exponential), but the rate is corpus-dependent: ~e^{-0.45d} on TeX vs e^{-0.53..0.65d}. The rule was renamed from "law" to "empirical rule". — [RL#L1177-1188](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1177); [RL#L1152-1156](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1152)
- Healing budget matters at large K. At K=32 with H=600, all-to-all (2.001) is worse than the ring (1.980). With H=1200 all-to-all recovers (1.837 vs ring 1.880). — [RL#L363-370](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L363); [RL#L441-445](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L441)
- Bus connectors (one shared rank-r channel per merged linear). A muP-style read scale of 20/√((K−1)r) works at every K. Best pbus vs all-to-all: K=8 1.985 (4.2M params, 153% of all-to-all's) vs 2.026; K=16 1.935 (36%) vs 1.943; K=32 1.878 (17%) vs 2.001; K=64 2.069 (8.5%) vs 2.192. At K=32, H=1200, sbus@128 scores 1.7679 vs all-to-all 1.8367. — [RL#L654-660](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L654); [RL#L537-539](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L537)
- Placement: the MLP input (fc) is the most valuable single read point (67% of the bus gain with ~31% of its params). At larger budgets, spreading rank over all linears is better. — [RL#L632-641](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L632)
- Robustness and hot-swap: wired compositions are fragile (ring +0.248 bpb with one expert missing; bus@32 +0.369). Expert dropout while healing cuts the degradation 3–5x (all@xdrop +0.046) at a cost of +0.05–0.07 on the full team. An *aligned* replacement (the old expert trained further) hot-swaps for +0.006–0.014. An independent replacement needs a 60-step re-heal. — [RL#L446-459](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L446); [RL#L621-631](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L621)

**Negative or neutral arrangements and communication**
- Negative or neutral: boosting/sequential experts (2.150 vs 2.027 heal_cross); recurrence and loops; answer-space self-conditioning alone (0.005 bpb vs 0.297 for a ring); global workspace (2.244 vs bus@64 2.056 at equal params); co-distillation rounds; gated bus; DiLoCo during phase A (BTX 1.816/1.839 vs no communication 1.798±0.016); periodic averaging (1.848/1.825/1.848); tethering; snapshot E2D; D2T decomposition of a pretrained LLM (stays ~8x worse in perplexity after healing). — [RL#L312-322](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L312); [RL#L429-435](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L429); [RL#L609-615](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L609); [RL#L778-787](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L778); [RL#L1232-1238](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1232); [RL#L201-212](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L201)

**BTX, joint MoE, single small model: when composition pays**
- BTX (non-FFN weights averaged plus a top-2 MoE of expert FFNs) wins when a shared seed exists. K=4 btx@x8 1.807 vs E2D hier 1.834. Without a shared seed, frozen-IO E2D wins. — [RL#L855-864](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L855)
- K=8, d=64, equal FLOPs: BTX@x40 (shared IO) **1.5879** vs E2D hier 1.696. K=16: BTX x60 **1.562** (2.2M params) ties E2D 1.559/1.567 (51M params, 23x larger). — [RL#L924-927](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L924); [RL#L1038-1041](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1038)
- BTX's advantage reverses with longer expert training: at T=800, BTX(shared IO) beats frozen-IO E2D by 0.073; at T=1600, E2D wins by 0.046 (two-seed means 2.236 vs 2.267). — [RL#L875-878](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L875); [RL#L890-891](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L890)
- Compute-optimal single small model ("sobering"): at K=4, d=32 it beats every composition at equal FLOPs (2.203). At d=64 the crossover runs from K=4 (single 1.777 < E2D 1.839) through K=8 (single 1.697 ≈ E2D 1.698) to K=16 (single 1.657 at full budget vs E2D 1.559/1.567). Locally at d=32 the margin (single − E2D frozen IO) is −0.23 / −0.10 / +0.075 / +0.215 for K=4/8/16/32. — [RL#L938-956](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L938); [RL#L989-1020](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L989); [RL#L1051-1054](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1051)
- Joint MoE from scratch (the same architecture BTX builds) is the real bar. The equal-FLOP table (tab:when), values joint MoE / BTX / E2D / single:
  - d=32, K=8, full corpus (10 epochs): **1.772±.012** / 1.798±.016 / 2.183±.016 / 2.104±.007
  - TeX (2 epochs): **2.098** / 2.194 / 2.599 / 2.433
  - d=32, K=16, ¼ budget: **1.742** / 1.782 / 1.968 / 2.043
  - ¼ corpus (32 epochs): 1.916 / **1.912**
  - ⅛ corpus, best checkpoint: **2.073** / 2.085 / – / 2.200
  - d=64, K=8: 1.585±.016 / **1.582±.008** / 1.698 / 1.697
  - d=64, K=16: 1.581±.007 (20% of budget, curve flat) / 1.570±.011 / **1.563±.006** / 1.657

  — [PAPER tab:when](git:origin/ccr-930d032e-oleun3:paper/main.tex); [RL#L1171-1175](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1171); [RL#L1228-1230](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1228)
- Batch-size reading: independent workers buy batch, not steps. The same MoE trained with 1x/2x/8x batch at equal FLOPs scores 1.762 / 1.776 / 1.846; BTX of 8 independent workers (1.816) sits between 2x and 8x. — [RL#L1066-1078](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1066)
- Data-limited regime, *with a correction*. The first reading: at ⅛ corpus BTX (2.095) beats the joint MoE (2.132), with the crossover at ~30 epochs. Corrected the same day: the joint MoE overfits (best checkpoint 2.073). With early stopping on both, joint still ties or wins at d=32 (gap +0.054/+0.045/−0.004/+0.012), so composition's advantage under repetition is *robustness to overfitting*, not a better optimum. — [RL#L1107-1132](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1107)

**GPU-scale toy merge**
- K=2, gpt2s experts (d192×12 → width 384, 60.3M) on FineWeb-Edu: experts 4.740/4.755 val loss, ensemble 4.632, healed **4.342** (perplexity 25% below the ensemble). Downstream it is still far below GPT-2: ARC-C 21.4, HS 36.6, LAMBADA 12.6%. — [RL#L380-390](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L380)

### Inferences
- The E2D literature line has two incompatible meanings of "dense":
  - From scratch, "dense" means a K×-wider model (the exact width merge).
  - In the HRM and E2D-1.2B lines, "dense" means a model of the *base's* size built by weight-space merging (task arithmetic).

  The degree rule, bus and healing machinery does not carry over to the parameter-capped 1.2B setting: a width merge of 1.2B models would exceed the 1.18B budget.
- The strongest robust from-scratch statement is narrow: composition ties or edges joint training only once the joint run saturates or repeats data (d=64, K≥8). At smaller scale it loses to both joint MoE and a compute-optimal single model.

### Gaps
- Stage 23 (PTB / WikiText-2 / BLiMP head-to-head): the paper's tables `tab:bench` and `tab:blimp` contain only published reference rows. No E2D rows were found in `paper/tables/bench_tables.tex` or in the log.
- There is no full-budget joint MoE at d=64, K=16; the joint MoE got 20% of the budget. Nor is there a single-epoch (non-repeated) corpus test at d=64, which the log names as the next test (RL#L1093-1094).

---

## Q2. HRM line (task experts from pretrained bases): which composition methods were tried, with what results on which splits, and what is the robust final result vs HRM-Text-1B?

### Takeaway
On Qwen2.5-0.5B and Qwen3-0.6B, the composition methods tried were task arithmetic, soups, BTX, TIES, TSV-M, Fisher merging, keep-MLP / partial task arithmetic, sparse MLP vectors, longer and extra experts, and the pretrained exact E2D merge with healing. They saturate on BoolQ (~82–84, set by the reading expert alone). On Qwen3 the MLP task vectors cause MMLU forgetting. Moving to LFM2.5-1.2B-Base (whose base already leads HRM on 5/6) with three LoRA r64 experts merged by task arithmetic λ=0.5 gives the best model. The hidden-split "6/6" did not survive a third split. **The robust result is 5/6 tasks ahead of HRM-Text-1B; pooled BoolQ is 84.5 vs 86.1 (behind by about 1.5 SE).** Reading soups, AdaMerging (2 variants), full-FT and extra-data CPU pilots all failed to close BoolQ.

### Cited Findings
**Protocols and the reference model**
- HRM-Text-1B is reported at ARC-C 81.9 / MMLU 60.7 / HS 63.4 / WG 72.4 / BoolQ 86.2. Its architecture: 16 layers, width 1536, recurrent H/L modules, prefix-LM, ~740 H100-hours. — [HRM](git:origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md)
- Our protocol is `scripts/gpu/evaluate.py`: 0-shot log-likelihood, lm-eval conventions, prefix-LM scored with a bidirectional prefix. HRM scores far below its reported numbers: first-500 items, ARC-C norm 44.2 / ARC-E 70.0 / WG 54.2 / BoolQ 86.2 / MMLU 53.8 / HS norm 42.0. Sanity check: Qwen2.5-0.5B MMLU 46.8 (published 47.5). — [HRM](git:origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md); [RL#L345-348](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L345)
- The "first 500 MMLU" protocol covers only 4 subjects. Protocol R uses MMLU random 500 (seed 0) with the other tasks limited to 500. HRM MMLU(R) = 54.4.
- Splits:
  - visible = items 0–499, used for selection
  - hidden = items 500–999; HRM there: 46.6 / 67.2 / 52.6 / 86.0 / 54.8 / 42.2, mean 58.2
  - split3 = items 1000–1999; HRM there: 50.0 / 70.7 / 52.1 / 86.1 / 57.1 / 40.1 (ARC-C has 172 items, WG 267)

  The hidden-split discipline was adopted from RSI-Exam / AutoResearch Arena audits. — [HRM](git:origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md); [RL#L1319-1322](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1319); [RL#L1430-1435](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1430)

**Phase 1: pretrained exact E2D merge with healing (Qwen2.5-0.5B + Instruct, 1331M)**
- Ensemble (exact merge, 0 steps): 33.4/64.2/56.2/68.4/46.2/52.4 (ARC-C n/ARC-E/WG/BoolQ/MMLU/HS n).
- Cross r64 healed 1500 steps on WikiText-103: 31.6/60.8/59.0/65.4/**38.0**/46.8. This is forgetting: MMLU −8.
- Diag control: 29.8/61.0/57.0/62.8/36.8/45.8.
- v5 (+ self-distillation λ=1): 30.8/63.6/57.4/67.0/44.0/50.0.

Cross beats diag on 5/6, but healing never beats the plain exact merge except on WG. A Qwen3-0.6B-Base + Qwen3-0.6B exact merge scores 32.8/61.6/59.2/69.2/40.0/49.6; its healing OOMed on a T4. — [HRM](git:origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md); [RL#L710-720](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L710); [RL#L919-922](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L919)

**Pretrained BTX probe on public family members (LM loss)**
- soup(Base, Instruct, Coder): 3.805 WikiText vs members 2.862–2.977. The Coder model drifted too far, and averaging its attention destroys the model. Base + Instruct are compatible but add no knowledge. — [HRM](git:origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md)

**Phase 2: task experts from one base (Qwen2.5-0.5B), first-500 protocol**
- Recipe: full fine-tunes, 1500 steps, bs 8, lr 1e-5; loss = CE over the options' summed log-probs + 0.1 LM. Groups: reading (BoolQ), knowledge (ARC/OBQA/SciQ/MMLU-aux), commonsense (WG/HS).
- Results: soup 45.6/74.8/62.4/75.4/45.0/53.2 = 59.4; BTX zero router 59.4; **BTX trained top-2 (1122M) 50.8/75.0/64.6/77.2/45.6/45.0 = 59.7**; HRM 58.4.
- Multi-task SFT controls: 1500 steps 56.8; 4500 steps (equal compute) 58.4. Composition adds 1.0–1.3 points over MTL (the mean's SE is ~0.9, so suggestive only).

— [HRM](git:origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md); [RL#L1114-1121](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1114)
- Held-out-task experts (RACE / SciQ+OBQA+QASC / CSQA+SIQA) do not transfer: soup 52.5, BTX 51.6 vs base 52.7. BoolQ collapses 65 → 47 because the yes/no format is never trained. — [RL#L1134-1139](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1134)

**Phase 3: Qwen3-0.6B-Base experts (first-500 protocol unless stated)**
- Base 37.4/61.8/62.6/72.4/48.4/51.0 = 55.6.
- Experts alone: reading BoolQ 84.0 (MMLU 34.8); knowledge ARC-C 58.8; common WG 65.4.
- Merges: soup 63.9 (0.60B); BTX top-2 64.1 (1.12B). — [RL#L1141-1150](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1141)
- Task arithmetic θ = base + λΣτ_i: λ 1/3 = 63.9; **λ 0.5 = 58.4/81.4/66.0/83.4/49.2/52.2 = 65.1**; λ 0.75 = 63.6; λ 1.0 = 60.4 (MMLU 39.4); reading-weighted [1,.5,.5] = 60.9; λ 0.4 = 64.2; + post-trained vector 64.7; knowledge-damped [.5,.3,.5] 63.8. MMLU falls monotonically with λ. — [RL#L1161-1169](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1161); [RL#L1190-1194](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1190)
- TIES (k=0.2, λ 1.0) 64.6 and TSV-M 64.5: no MMLU gain. Diagnosis: no expert beats the base on MMLU. — [RL#L1240-1244](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1240)
- Paired random MMLU (first 500 of the seed-0 shuffle): HRM 54.4, base 55.0, ta0.5 52.8. Over 2000 items: base 52.2, ta0.5 50.3. — [RL#L1268-1271](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1268)
- Partial task arithmetic, protocol R, visible (ARC-C n/ARC-E/WG/BoolQ/MMLU/HS n):

  | merge | scores | wins vs HRM |
  |---|---|---|
  | ta0.5 | 58.4/81.4/66.0/83.4/52.8/52.2 | 4/6 |
  | **keep_mlp** (base MLPs kept) | 47.8/77.2/63.4/78.6/**55.0**/53.0 | **5/6** |
  | keep_attn | 50.0/80.6/63.6/81.2/52.4/54.2 | |
  | keep MLP 8-19 | 52.4/79.0/64.4/80.6/54.2/52.0 | |
  | keep MLP 0-13 | 55.2/80.6/64.6/78.4/53.8/51.0 | |

  Reading: MLP task vectors cause the MMLU forgetting; attention vectors carry the format gains. — [RL#L1276-1286](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1276)
- BoolQ attempts, all 4/6:
  - mlp_read05: BoolQ 82.2 / MMLU 53.6
  - attn_r1_keepmlp: 82.0 / 53.4
  - sparse reading MLP top 10%: 82.2 / 53.6
  - sparse reading MLP top 30%: 82.8 / 53.4
  - attn_r1_mlp_read05: 82.2 / 51.4
  - attn075_keepmlp: 80.6 / 52.8

  "BoolQ saturates at ~82-83 ... every BoolQ gain costs ~1.4 MMLU points." — [RL#L1324-1339](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1324)
- Fisher merging (visible, R):

  | variant | scores | wins |
  |---|---|---|
  | experts only | 54.6/81.4/65.8/82.6/52.0/47.0 | |
  | base as knowledge member | 52.2/79.2/64.0/80.4/53.8/48.4 | |
  | scaled x2 | 62.6/79.4/64.8/83.0/52.8/36.2 | 3/6 (HS collapses) |

  No gain over keep_mlp. — [RL#L1342-1348](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1342)
- Hidden split (500–999):

  | model | scores | mean |
  |---|---|---|
  | keep_mlp | 49.6/76.6/61.2/75.4/48.0/51.0 | 60.3 (4/6) |
  | base | 38.0/65.2/57.4/67.6/50.0/48.6 | 54.5 |
  | HRM | 46.6/67.2/52.6/86.0/54.8/42.2 | 58.2 |

  The visible MMLU parity was partly selection: pooled 1,000 MMLU items give HRM 54.6, base 52.5, keep_mlp 51.5. — [RL#L1349-1371](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1349)
- GPU q3b (visible, R):
  - BoolQ expert trained 3000 steps: BoolQ 82.2 (vs 84.0 at 1500 steps), and it wrecks the other tasks (MMLU 23.6)
  - MMLU aux+val expert: MMLU 52.8, below the base's 55.0
  - km_r2: 5/6
  - 4-expert TA: 4/6
  - btx2: mean 64.6

  "Both blockers are limits of the 0.6B base." — [RL#L1373-1383](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1373)

**Phase 4: Qwen3.5-0.8B-Base**
- Base (visible, R) 40.2/67.8/61.2/70.2/52.6/53.6: no MMLU or BoolQ advantage. Expert training OOMed on a T4 (752M params, 248k vocab, fp32 AdamW). — [RL#L1387-1391](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1387)

**Phase 5: LFM2.5-1.2B-Base (1.17B), LoRA r64 experts merged into full weights, protocol R**
- Base visible: 49.2/77.4/57.6/72.8/56.8/52.6, ahead of HRM on 5/6 alone. Base hidden: 51.4/76.8/60.0/71.2/52.4/50.4 (4/6). — [RL#L1393-1399](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1393); [RL#L1410](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1410)
- Visible merges:

  | merge | scores | wins |
  |---|---|---|
  | reading LoRA alone | 51.8/78.2/60.4/83.8/41.8/53.6 | |
  | base + 0.5·reading | 54.8/78.4/61.0/84.2/55.8/52.6 | 5/6 |
  | read10_keepff | 53.8/77.0/61.4/83.0/54.2/52.4 | |
  | **lfm_ta05** | 67.2/87.6/67.0/82.6/58.2/58.8 | 5/6, mean 70.2 |
  | keepff | 60.0/84.2/64.8/82.8/59.2/56.6 | |
  | r1_rest05 | 65.4/85.8/66.8/83.0/55.0/59.4 | |

  On LFM, full TA costs **no MMLU** (58.2 vs base 56.8), unlike Qwen3. BoolQ stalls ~84 (only 1.4% of inputs exceed the 384-token training context). — [RL#L1402-1415](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1402)
- Hidden split: lfm_ta05 67.8/86.8/66.4/86.4/55.4/58.0, mean 70.1, **6/6** vs HRM. BoolQ +0.4 and MMLU +0.6 are within 1 SE. Composition adds BoolQ +15.2 and ARC-C +16.4 over the base on hidden items. — [RL#L1416-1428](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1416)
- Third split (1000–1999): lfm_ta05 65.1/88.5/72.7/84.4/58.9/55.7 → **5/6**. Pooled 0–1999: BoolQ 84.5 vs 86.1 (−1.6, ~1.5 SE); MMLU 57.9 vs 55.9. "The robust result is 5/6." — [RL#L1430-1437](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1430)
- Model card draft (pooled, n-weighted, up to 2,000 items):

  | model | ARC-C/ARC-E/WG/BoolQ/MMLU/HS | mean |
  |---|---|---|
  | HRM-Text-1B | 46.1/69.7/53.1/**86.1**/55.9/41.1 | 58.7 |
  | LFM2.5-1.2B-Base | 50.3/77.1/58.8/72.0/54.6/51.5 (items 0–999) | 60.7 |
  | E2D-LFM2.5-1.2B-TA | **67.1/87.8/68.0**/84.5/**57.9/57.0** | **70.4** |

  The parameter margin is only 10M (1.17B vs 1.18B). — [MCD](git:origin/ccr-930d032e-oleun3:docs/model_card_draft.md)
- Reading-expert seed variance: a second reading LoRA (seed 1) alone scores BoolQ 85.0 (seed 0: 83.8). — [RL#L1426](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1426)
- Reading soup (seeds 0–2):

  | merge | split | scores | wins |
  |---|---|---|---|
  | readsoup alone | visible | BoolQ 83.8 | |
  | soup_ta05 | visible | 66.8/87.6/67.6/83.6/57.8/58.8 | 5/6 |
  | soup_ta05 | split3 | 66.3/88.9/71.5/**85.5**/58.7/56.1 | 5/6 |
  | soup_r1 | split3 | 66.3/86.3/71.9/85.6/54.3/58.1 | 4/6 |

  The soup adds ~1 BoolQ point but stays below 86.1; a larger reading weight costs MMLU. — [RL#L1439-1448](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1439)
- CPU pilot gate (user directive, Dec 14): a new method reaches the GPU only if it beats the current one in a CPU pilot, or if P(improves) ≥ 0.7.
  - Pilot 1 (LFM2.5, reading, 200 steps × bs4): LoRA r64 79.3 vs full FT with Adafactor lr 1e-5 74.3.
  - Pilot 2: LoRA 82.0 vs + BoolQ natural perturbations 81.3.

  The same LoRA config gave 79.3 and 82.0 in two kernels, i.e. about ±2 points of noise at 300 items. — [RL#L1450-1481](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1450)
- AdaMerging (layer-wise λ[layer, expert], 48+3 scalars, fitted on boolq_np / ARC val / MMLU val / WG+HS train tails):
  - ada_vis: 68.2/89.0/67.0/**80.0**/58.2/**51.2** vs ta05 67.2/87.6/67.0/82.6/58.2/58.8. BoolQ −2.6, HS −7.6. The objective pushed the reading λ down (0.04–0.47).
  - Reading-only ada2: 66.4/87.8/66.4/80.8/58.4/58.4 vs soup_ta05 83.6 BoolQ. Fitting on BoolQ perturbations does not transfer to BoolQ.

  "BoolQ line paused." — [RL#L1487-1502](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1487)
- Routed task vectors (Duet patch): implemented (`e2d/routed.py`, `scripts/gpu/build_routed.py`) but never run. The gate estimate gives P(robust 6/6) ≈ 0.05 on Qwen3 and ≈ 0.15 on LFM, because routing caps BoolQ at the reading expert. Any parameter-adding method is ruled out by the 1.18B cap. — [RL#L1461-1481](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1461)
- Comparison table on the same protocol (visible, 15 models): E2D-LFM2.5 ranks #1 on ARC-C/ARC-E/WG, #2 on BoolQ/MMLU, #3 on HS. Qwen2.5-1.5B mean 63.2 vs ours 70.2. Reasoning/chat models (LFM3-1.7B, Youtu-LLM-2B) sit near chance on ARC-C under log-likelihood scoring, which "says little about the models". — [AR docs/COMPARISON.md](git:origin/autoresearch/e2d-1.2b:docs/COMPARISON.md)

### Inferences
- In this line, gains come from (a) the base model and (b) in-distribution task SFT. Merge-rule choice moves the mean by ≤ ~1–2 points; TA λ=0.5 has been the best or tied rule on every base.
- BoolQ is capped by the best single reading expert (Qwen3 84.0; LFM 83.8/85.0). Any merge sits at or below that expert. To pass HRM's 86.1 pooled, a reading expert must exceed ~86–87 alone.
- MMLU forgetting under TA is base-dependent: strong on Qwen3-0.6B, absent on LFM2.5-1.2B. Whether LFM2-1.2B (the E2D-1.2B base) behaves like LFM2.5 is untested.

### Gaps
- No full fine-tune of the 1.17B BoolQ expert was run on GPU; only a 200-step CPU pilot. Nor was any LFM2.5 expert trained with held-out early stopping (code added in the Duet patch).
- GSM8K/MATH (generation) were never evaluated ("to do" in HRM_TEXT). Generation quality was not tested.

---

## Q3. The E2D-1.2B autoresearch session (LFM2-1.2B, light benchmark): the 10 rounds, scores, and reasons for discard

### Takeaway
Ten data-free or near-data-free merge rules were tested on top of three weak LoRA branches (rank 16, 150 steps). None passed the keep rule (score − B2 > 2·max std, i.e. > ~0.759). The best, KnOTS-TIES, scored 0.7356±0.0102 vs task arithmetic 0.7300±0.0145. The session's conclusion: at this branch strength the merge rule is not the bottleneck; branch strength is. The full-budget branch kernel (1500 steps, bs 8, LoRA r64; GPU queue #1) was configured on Dec 18 with user approval. No result for it is committed.

### Cited Findings
- Objective: build E2D-1.2B on `LiquidAI/LFM2-1.2B` (not LFM2.5-1.2B-Base). LoRA task branches are composed into one dense model of the base's size. Kept changes must be describable methods, not hyper-parameter tweaks. — [AR .auto/prompt.md](git:origin/autoresearch/e2d-1.2b:.auto/prompt.md)
- Light benchmark (frozen): zero-shot log-likelihood on BoolQ (validation items 2000–3269), ARC-Easy (*validation* split), and WinoGrande (validation items 1000–1266). Each seed s∈{0,1,2} samples 100 items per task. Score = mean over seeds of the 3-task mean; std = item-sampling std across seeds (branch training fixed at seed 0). Evaluation runs on a Kaggle CPU kernel (4 cores, fp32). Branches were trained once on a Kaggle T4 with fp16 autocast. — [AR .auto/benchmark.md](git:origin/autoresearch/e2d-1.2b:.auto/benchmark.md)
- Baselines: B1 = LFM2-1.2B as released, **0.6944 ± 0.0084**. B2 = three LoRA branches (r16, 150 steps × bs 4; groups reading / knowledge / common) merged by TA λ=0.5, **0.7300 ± 0.0145** (time_s 2964). Pipeline: τ_i = (α/r)·B_i·A_i per adapted matrix; W = W_base + 0.5·Στ_i. — [AR .auto/log.jsonl](git:origin/autoresearch/e2d-1.2b:.auto/log.jsonl); [AR pipeline.py](git:origin/autoresearch/e2d-1.2b:e2d/e2d12b/pipeline.py)
- Rounds (all discarded):

  | Round | Method | Score ± std | time_s | Reason |
  |---|---|---|---|---|
  | R1 | DARE (drop 0.9, rescale) + TA λ 0.5 | 0.7200 ± 0.0203 | 2463 | Rank-16 LoRA vectors are already low-rank and small; random drop adds noise (−0.010). |
  | R2 | Model Breadcrumbs (keep 85–99th magnitude percentile) | 0.7178 ± 0.0096 | 2509 | Cutting the top-1% outliers removes useful signal (−0.012). |
  | R3 | Consensus/TALL masks (λ_t 0.4, ≥2 branches agree) | 0.7244 ± 0.0184 | 2947 | Branches on different tasks share few entries; masking removes task-specific ones. |
  | R4 | Model Stock (per-matrix t from branch cosine) | 0.6944 (= B1) | 2539 | Near-orthogonal task vectors give t≈0, collapsing to the base. Model Stock assumes same-task fine-tunes. |
  | R5 | PCB-merging (keep 20%) | 0.6956 ± 0.0084 | 3003 | Softmax over millions of entries gives near-uniform tiny weights, collapsing to the base. |
  | R6 | Iso-C (flattened spectrum, TA Frobenius norm) | 0.7233 ± 0.0153 | 2936 | A sum of three rank-16 vectors has little spectral imbalance. |
  | R7 | Ensemble-to-dense distillation (40 CPU LoRA steps, KL to the branch-ensemble distribution) after TA | 0.7244 ± 0.0150 | 3963 | 40 steps barely move the student; needs hundreds of GPU steps. |
  | R8 | Orthogonality-adjusted TA (λ_i = 1/(1+Σ_j relu cos_ij), ≈1) | 0.7300 ± 0.0167 | 2872 | Doubling the effective λ (0.5 → ~1) changes nothing; the merge is insensitive to the global scale between 0.5 and 1. |
  | R9 | KnOTS-TIES (shared SVD basis of concatenated LoRA updates, TIES on coefficients, λ 1) | **0.7356 ± 0.0102** | 5291 | Best and lowest std, but +0.0056 < 2·std; merge 1.8x slower. |
  | R10 | B-space calibration (divide shared B directions by soft branch count, rescale to TA norm) | 0.7289 ± 0.0195 | 2584 | The branches share few B directions. |

  — [AR .auto/log.jsonl](git:origin/autoresearch/e2d-1.2b:.auto/log.jsonl); [AR .auto/prompt.md](git:origin/autoresearch/e2d-1.2b:.auto/prompt.md)
- Ideas listed but not scheduled: MEO (Merging Experts into One), kept as background for an MoE-to-dense variant. The ideas file states it does not repeat log methods (TA grid, TIES, TSV-M, Fisher, keep-MLP, sparse MLP, AdaMerging, reading soups, routed TVs, BTX, longer/full-FT/extra-data experts). — [AR .auto/ideas.md](git:origin/autoresearch/e2d-1.2b:.auto/ideas.md)
- GPU queue (12 GPU h/week cap):
  1. Full-budget branches: `task_sft.py --base LiquidAI/LFM2-1.2B --group {reading,knowledge,common} --steps 1500 --bs 8 --lora 64 --save_adapter`, then the HRM-suite eval on items 0–499 and 500–999 of TA λ0.5 (~4 GPU h).
  2. KnOTS-TIES at full budget; expected 0 to +1 point, confidence ~0.35.
  3. Ensemble distillation, 600 steps × bs 8 on GPU; expected 0 to +2, confidence ~0.3.

  Only the 150-step branch kernel (e2d12b-x, ~0.5 GPU h) was logged as submitted. — [AR .auto/gpu_queue.md](git:origin/autoresearch/e2d-1.2b:.auto/gpu_queue.md)
- The last commit, e75ec2c (Dec 18), only parameterises `make_e2d12b_kernel.py` (--lora, --bs, --slug, 5-hour cap) for "full-budget branch kernel (GPU queue #1, user-approved): 1500 steps, bs 8, LoRA r64". — commit e75ec2c
- MODEL_CARD.md (draft, not published) records the LFM Open License v1.0 conditions: commercial use only under USD 10M annual revenue; redistribution must ship the license and mark modified files; trademark limits; automatic termination on breach. Light result: B1 0.6944 → E2D-1.2B 0.7300. — [AR docs/MODEL_CARD.md](git:origin/autoresearch/e2d-1.2b:docs/MODEL_CARD.md)

### Inferences
- The light benchmark has ~0.01–0.02 seed std (300 items per task across seeds), so the keep threshold of ~+0.029 over B2 is large relative to any merge-rule effect seen in the HRM line (≤ ~1–2 points). It can confirm only big effects, such as branch strength or new data.
- The R4/R5 collapses and the R8 scale insensitivity are consistent with the HRM finding: with near-orthogonal task vectors from different task groups, interference-reduction rules have little to fix.

### Gaps
- No full-budget LFM2-1.2B numbers exist yet (queue #1 kernel prepared, no committed result). LFM2-1.2B has not been measured on the HRM suite at all, so its gap to HRM-Text-1B and to LFM2.5-1.2B-Base is unknown.

---

## Q4. What do the other branches (main, autoresearch/e2d-skill-test, claude/project-thread-xtd52c) contain that differs or adds methods?

### Takeaway
`main` is a stale snapshot of ccr as of ~Dec 6 (log ends at Stages 94–95). It has no HRM work beyond the reference evals and probes, and no routed, ada_merge or e2d12b code. `autoresearch/e2d-skill-test` is an 8-round CPU hyper-parameter pilot on the from-scratch E2D (d=32), where a higher LR (6e-3) gave the largest gain. `claude/project-thread-xtd52c` adds only the late-branching negative result, with numbers slightly different from ccr. The Duet patch (routed task vectors and held-out early stopping) lives on ccr, not on a separate branch.

### Cited Findings
- `origin/main`: 5 commits not in ccr, all merges (PR #1 Nov 30, "just do it" Dec 2, PR #3 Dec 3, PRs #4/#5 Dec 6). Its `docs/RESEARCH_LOG.md` has 1,010 lines and ends at "Stages 94 + 95 (Kaggle d=64)". Its `HRM_TEXT.md` has only the reference-eval and pretrained-BTX-probe sections. `git ls-tree` finds no `routed`, `ada_merge` or `e2d12b` files. — `git log origin/ccr-930d032e-oleun3..origin/main`; `git show origin/main:docs/RESEARCH_LOG.md`
- `autoresearch/e2d-skill-test`. Goal: "Lower val bpb of CPU E2D pilot: K=4 d=32 L=4 h=1 T=800 H=300 shared_io, hier@600-0, mean of seeds 0,1". Baseline 2.5305 (220 s); keep if ≤ 2.505. The prompt says it "replaces BoolQ goal: premise not in repo". — [ST .auto/prompt.md](git:origin/autoresearch/e2d-skill-test:.auto/prompt.md)
- Rounds (each a single flag vs the baseline; mean val bpb over 2 seeds):

  | Round | Flag | val bpb | Status |
  |---|---|---|---|
  | R1 | `--lr 0.006` | **2.3594** | |
  | R2 | `--hlr 0.002` | 2.4214 | |
  | R3 | `--bs 64` | 2.3647 | 420 s |
  | R4 | `--h 2` | 2.5369 | discard |
  | R5 | `--L 6` | 2.5096 | discard |
  | R6 | `--seq 256` | 2.5344 | discard |
  | R7 | `--H1 400` | 2.5305 | commit message: "baseline rerun" |
  | R8 | `--lr 0.0015` | 2.7226 | |

  — [ST .auto/rounds.out](git:origin/autoresearch/e2d-skill-test:.auto/rounds.out); commits 1a4dc1a…96b0ef7
- Its GPU queue (not run):
  1. Confirm lr 6e-3 / hlr 2e-3 at d=64, K=16 (`--shared_io --lr 0.006 --hlr 0.002 --methods hier@600-0`); expected gain 0–3%.
  2. An lr × hlr sweep, since the optimum is not bracketed.
  3. The BoolQ goal needs pilot code that is not on main.

  — [ST .auto/gpu_queue.md](git:origin/autoresearch/e2d-skill-test:.auto/gpu_queue.md)
- `claude/project-thread-xtd52c` (forked Dec 7). Late branching (`moebranch@f`, K=8, d=32, shared_io, equal FLOPs): joint MoE for a fraction f of the budget, then 8 domain branches, then a weight average. Joint at branch point 1.928/1.825/1.783 → averaged **2.057/1.895/1.814** for f = 0.25/0.5/0.75. Joint continuation 1.769; fully joint 1.762; BTX x64 1.816. Untested variants it lists: iid shards, a *logit ensemble* (instead of a weight average) of the branches, and DiLoCo-style periodic re-averaging. — [CL](git:origin/claude/project-thread-xtd52c:docs/RESEARCH_LOG.md); commit 81a34c2
- The ccr log records the same experiment with slightly different numbers: joint at branch 1.936/1.825/1.786, averaged 2.064/1.895/1.821, continuation 1.765. These are likely separate runs (the claude branch notes parallel relaunches after a container restart). — [RL#L1096-1105](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1096); contradicted in detail by [CL](git:origin/claude/project-thread-xtd52c:docs/RESEARCH_LOG.md)
- Duet patch on ccr (commit 54aa335, Dec 14), "from the Claude Duet thread (user-approved; 7 parts, md5 and sha256 verified)":
  - Routed task vectors: the shared model stays intact; each expert's task vector becomes a rank-r SVD on every Linear; a logistic router on the mean mid-layer hidden state picks one expert or none per sequence. Rank 0 + a fixed router reproduces the expert (max logit diff 1.9e-4); rank 4 keeps 34% of ‖τ‖².
  - `task_sft.py --holdout N --eval_every K`: early stopping on held-out train items.
  - `mixture(seed≠0)` now reshuffles examples.
  - The q3c kernel was not pushed (gate).

  — [RL#L1461-1473](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1461)

### Inferences
- The skill-test result suggests the from-scratch pilot was under-tuned: lr 3e-3 is likely below optimum at d=32. Several earlier small-scale comparisons may therefore carry LR confounds, though comparisons within a stage shared settings. This branch's results are hyper-parameter tweaks, not E2D methods, and apply to the toy pipeline only.
- Neither non-ccr branch contains HRM-line or LFM results that ccr lacks. For E2D-1.2B planning, ccr plus autoresearch/e2d-1.2b are the authoritative sources.

### Gaps
- The skill-test branch does not say whether R1–R3 were "kept" (they pass ≤ 2.505) or combined. Rounds appear independent single-flag tests against the baseline.

---

## Q5. Cross-cutting lessons, and open questions

### Takeaway
Consistent lessons:
- Base strength and branch/expert strength dominate. The merge rule is second-order (HRM line and E2D-1.2B session).
- On pretrained bases, merges are capped by the best single expert on its task (BoolQ).
- MLP task vectors drive knowledge forgetting on Qwen3 but not on LFM2.5.
- Healing pretrained merges on narrow data causes forgetting.
- Selection on visible items inflates claims, so third-split confirmation is necessary.
- From scratch, the exact merge plus connector-only healing at the lowest level works, while top-level full healing, communication schemes and recurrence do not.

### Cited Findings
- Merge rule second-order: TA λ0.5 (65.1) ≥ TIES (64.6) ≥ TSV-M (64.5) on Qwen3. Fisher < keep_mlp. AdaMerging loses BoolQ/HS. On LFM2-1.2B light branches, all 10 rules fall within noise of TA, and R8 shows scale insensitivity between λ 0.5 and ~1. — [RL#L1240-1244](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1240); [RL#L1342-1348](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1342); [AR .auto/prompt.md](git:origin/autoresearch/e2d-1.2b:.auto/prompt.md)
- BoolQ ceiling set by the reading expert: "The reading expert alone scores 84.0, so no merge of these experts can pass 86.2." On LFM, reading experts score 83.8 / 85.0 and the soup adds ~1 point. — [RL#L1329-1331](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1329); [RL#L1439-1446](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1439)
- Longer or larger expert training does not fix it: a 3000-step BoolQ expert scores 82.2; full FT 74.3 vs LoRA 79.3 in the CPU pilot; extra natural-perturbation data −0.7. — [RL#L1373-1383](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1373); [RL#L1475-1478](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1475)
- MLP forgetting: Qwen3 keep_mlp restores MMLU(R) 52.8 → 55.0 on visible, but on hidden it is 2 below the base. Raising attention λ also costs MMLU. On LFM, TA costs no MMLU (58.2 vs 56.8). — [RL#L1276-1286](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1276); [RL#L1338-1339](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1338); [RL#L1411-1412](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1411)
- Healing a pretrained width merge on WikiText causes forgetting (MMLU −8). Self-distillation to the ensemble recovers most of it (38.0 → 44.0) but never beats the plain exact merge except on WG. — [RL#L710-720](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L710); [RL#L919-922](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L919)
- Selection effects and noise: visible "MMLU parity" disappeared on hidden items, and the hidden "6/6" became 5/6 on split3. CPU pilot noise is ±2 points at 300 items, so ≥1,000 items are recommended. — [RL#L1356-1362](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1356); [RL#L1430-1435](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1430); [RL#L1478-1479](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1478)
- In-distribution SFT is required: held-out-task experts do not transfer (BoolQ 65 → 47). — [RL#L1134-1139](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1134)
- Experts must stay near a common ancestor for weight averaging. The Coder member destroys a soup, and averaged late branches lose to the branch point. — [HRM](git:origin/ccr-930d032e-oleun3:docs/HRM_TEXT.md); [RL#L1096-1105](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1096)
- From scratch: "heal at the lowest level, merge exactly, and touch the top level only through connectors". Full top-level heals destroy Δ (K=4: 1.916 → 1.972; K=8: 1.760 → 1.847). — [RL#L662-668](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L662); [RL#L736-742](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L736)
- Three communication channels fail at toy scale: weight averaging, DiLoCo outer optimizer, logit co-distillation. "Workers buy batch, not steps." — [RL#L1232-1238](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1232)
- Ideas from the literature logged but not run:
  - MERIT: split data by gradient conflict rather than task family
  - CUSD: common vs unique task-vector directions (approximated via TIES/TSV-M only)
  - NoLoCo gossip
  - LoKI knowledge implanting
  - task-vector reuse along trajectories
  - Theta-inspired learned per-layer coefficients (tested as AdaMerging)

  — [RL#L1213-1226](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1213); [RL#L1297-1299](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1297); [RL#L1309-1318](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1309)
- Standing user directives:
  - Once a model beats HRM-Text-1B on all six tasks, switch the comparison to models under 10B.
  - Real code and evals only.
  - Ask before publishing to HF.
  - CPU pilot gate before GPU (P ≥ 0.7, or the pilot wins).
  - The E2D-1.2B session's own policy: auto-submit GPU work if the light gain is ≥ 1×std or P(full gain) ≥ 0.5, with a cap of 12 GPU h/week.

  — [RL#L1288-1296](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1288); [RL#L1450-1454](git:origin/ccr-930d032e-oleun3:docs/RESEARCH_LOG.md#L1450); [AR .auto/prompt.md](git:origin/autoresearch/e2d-1.2b:.auto/prompt.md)

### Inferences
Implications for E2D-1.2B planning, drawn from the cited findings:
1. Run GPU queue #1 first: full-budget r64/1500-step branches on LFM2-1.2B, scored on the HRM suite over visible, hidden and split3. The light benchmark cannot discriminate merge rules.
2. Measure LFM2-1.2B base on the HRM suite, to see whether it behaves like LFM2.5-1.2B-Base (base already 5/6, no MMLU forgetting) or like Qwen3.
3. Any BoolQ attempt should target the reading expert's *standalone* accuracy (> ~87), for example via held-out early stopping (already coded), multi-seed selection, or better data. A merge rule alone will not do it.
4. Re-test KnOTS and real-budget distillation (R7) only once branches are strong.
5. The from-scratch lessons (exact merge, bus, degree rule, frozen IO) apply to E2D-1.2B only if a width-merge variant is allowed to exceed the base's parameter count. That conflicts with the HRM-matched ≤1.18B constraint, which LFM2-1.2B (1.17B) already nearly fills.

### Gaps
Open questions the repo leaves unresolved:
- Does composition beat a full-budget joint MoE at d=64, K=16, or on a single-epoch corpus?
- Can a BoolQ expert surpass 86–87 alone on any ≤1.18B base?
- Do routed task vectors help when the parameter cap is lifted?
- Is a logit-ensemble of late branches better than weight averaging (listed as untested on the claude branch)?
- Does LFM2-1.2B (vs LFM2.5-1.2B-Base) show MMLU forgetting under TA?
- Does KnOTS help with strong branches?
- How do generation benchmarks (GSM8K/MATH) fare? They were never run.
