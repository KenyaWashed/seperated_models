# Theory of composing independently trained experts (E2D)

## 1. Exact merge (function preservation)
K experts with the same shape are merged into one model of width K*d with block-diagonal weights, per-expert
normalisation and the head [U_1 ... U_K]/K. The merged logits equal the mean of the experts' logits.
**Every** connector pattern (topology A, bus, attention bus, low-rank links) adds terms that are zero at initialisation.
So all arrangements start from the same function, and differences after healing are caused by the arrangement alone.
This holds for toy GPTs (e2d/merge.py), unequal widths (merge_hetero) and pretrained LLaMA/Qwen2/Qwen3 checkpoints
(e2d/hf_merge.py, including Qwen3's per-head q/k norms). Measured max deviation: 1e-7 to 5e-5.

## 2. Local additive degree law (Stage 37)
d_in(i) = number of experts that i reads; d_out(i) = number that read i.
    gap(A) = (1/K) sum_i [ alpha e^{-a d_in(i)} + (1-alpha) e^{-a d_out(i)} ]   (normalised: none = 1, all-to-all = 0)
Fit on 23 wirings at K=8: a = 0.67, alpha = 0.77, R^2 = 0.93. Zero-shot on the generalist-hub run: R^2 = 0.95.
Interpretation: each neighbour that an expert reads supplies about half (1 - e^{-0.67} = 0.49) of what that expert
still misses, independently of the other neighbours. The global spectral gap does NOT predict healing (rho = -0.36).

**Proposition 1 (degree balance).** For a fixed edge count m, the gap is minimised by graphs whose in- and out-degrees
are all equal to m/K. Proof: by Jensen, since e^{-ax} is convex and sum_i d_i = m.

**Corollary 2 (linear-cost composition).** For a target gap eps, a d-regular wiring with d = ceil(ln(1/eps) / a)
suffices, independently of K. Connector cost is O(K d), not O(K^2).
Example: a = 0.67 and eps = 5% give d = 5, so composing K = 1000 experts needs 5 links per expert, not 999.

**Known deviation.** High-degree hubs heal better than the additive law predicts (star: 0.30 measured vs 0.44
predicted), so there is a super-additive interaction term. Pre-registered prospective test: Stage 38.

## 3. Bus connectors (Stage 39)
A bus is one shared rank-r channel per merged linear: z = sum_j A_j x_j, and y_i += B_i (z - A_i x_i).
In the degree law it is d_in = d_out = K - 1 at cost O(K r d). It is a virtual hub that is not an expert.
Attention bus: y_i += B_i sum_{j != i} softmax_j(q_i . k_j) A_j x_j, a per-token dynamic topology.
Prediction from the law: bus ~ all-to-all, if link rank is not the bottleneck.

## 4. Iterative refinement of a composition (proposals, Stage 47)
Stage 38 measured that recurrence over a fixed sparse wiring does not densify it: healing is local per pass.
Diffusion models and HRM do refine across passes, so the open question is what has to change between passes.
- **Consensus self-conditioning (answer space).** Round r feeds softmax(logits_{r-1}) @ E back into the input. With a
  merged E, every expert reads the group's previous answer. The experts interact through answers instead of hidden
  states; the cost is K*d gate parameters and R forward passes. It is causal because position t only uses its own
  previous prediction. Analogue: self-conditioning in diffusion LMs, debate and voting among agents.
- **Two timescales (HRM H/L).** Fast local passes (ring) alternate with a slow global channel (bus or hub expert).
  Prediction: recurrence helps only when each pass carries GLOBAL information (bus), not with a local ring.
- **Butterfly schedule.** Pass p uses the sparse graph i <- i xor 2^p. After log2 K passes every expert has a path to
  every other at degree 1 per pass, as in an FFT or all-reduce. The local law predicts little gain; it is a direct test
  of whether multi-pass routing can replace degree.
- **Denoising composition.** Train the connectors to map a corrupted group state to the clean one: the merged model at
  noise level t sees experts whose hidden states are dropped or noised and must recover the ensemble. This would make
  the composition robust to missing experts (graceful degradation, expert hot-swapping).

**Budget caveat (Stage 44c).** Proposition 2 is about a FIXED healing budget. At K=32 with H=600, fixed-degree wirings
beat all-to-all. With H=1200 all-to-all is best again (1.837 vs ring 1.880). Dense wiring has more capacity but needs a
healing budget that grows with K. The degree law describes what a given budget can extract.

## Exact-merge monotonicity (why "heal low, merge exactly" works)
**Proposition 3.** Let groups g = 1..G have logits z_g(x), and let the exact merge output z̄ = (1/G) Σ z_g (E2D merge with head/G).
Cross-entropy ℓ(z, y) = logsumexp(z) − z_y is convex in z. By Jensen, ℓ(z̄, y) ≤ (1/G) Σ ℓ(z_g, y), so
L(merge) ≤ mean_g L(group g) for every token, and therefore in expectation.
The gap (the *ensemble gain* Δ) is the Jensen gap of logsumexp: Δ = (1/G)Σ lse(z_g) − lse(z̄) ≥ 0, which grows with the
disagreement between the groups.
Corollary: if healing does not change the groups' disagreement much, then L(merge) ≈ mean L(group) − Δ with Δ roughly
constant, so every bpb gained at the cheap low level passes through one-for-one, and the exact top-level merge adds Δ for free.
Measured (Stage 69, K=4, pairs): Δ = 0.075 (pairs healed 1000 steps), 0.073 (1200), 0.077 (800). Δ is nearly constant, as
predicted, so the schedule should maximise low-level healing and add top-level healing only when it beats Δ-preserving
exactness. Full top-level healing lowers Δ (the groups co-adapt and stop disagreeing), which is consistent with
1000-100 being worse than 1000-0.
**Second-order form of the ensemble gain.** Write z_g = z̄ + ε_g with Σ_g ε_g = 0. Expanding lse to second order around z̄
gives lse(z_g) ≈ lse(z̄) + pᵀε_g + ½ ε_gᵀ(diag p − ppᵀ)ε_g, where p = softmax(z̄). The linear terms cancel on average, so

  Δ ≈ ½ · (1/G) Σ_g Var_{p}(ε_g),   with Var_p(ε) = Σ_v p_v ε_v² − (Σ_v p_v ε_v)²,

which is half the logit disagreement measured under the merged predictive distribution. Consequences:
- Δ grows with disagreement only where the merged model puts probability mass. Disagreement on tokens it already
  rules out is free.
- Specialising groups (Stage 71) raises Var_p(ε) sharply (Δ 0.078 → 0.20), but it also raises each group's own loss.
  The two effects trade roughly one-for-one up to about 50% own-domain data (Stage 73).
- Top-level co-training pulls the ε_g toward 0 and so destroys Δ. A level-2 heal must therefore lower the mean loss by
  more than the Δ it removes, which it did not do in Stages 68-69.
