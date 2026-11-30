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
