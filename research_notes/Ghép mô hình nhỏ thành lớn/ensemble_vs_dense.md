# Can a composition of several small LMs match a larger dense model? Evidence and scaling laws (for E2D: 3 × Qwen2.5-0.5B vs Qwen2.5-1.5B)

Labels: **[2025]** / **[2026]** mark recent work. "Verified" means read in a primary source (paper abstract on the Hugging Face papers API, an official model card, or the Qwen blog source). Lines marked "(via search summary)" come from web-search summaries of the paper because arxiv.org could not be reached from this session; treat those numbers as likely but not checked against the PDF.

## 1. Logit and probability ensembles of LMs: gain over the best member, and do ensembles of small models reach a larger sibling?

### Takeaway
Published LLM ensembles usually beat their best member by about **1–3 accuracy points** on multiple-choice and knowledge benchmarks (MMLU, ARC-C), sometimes by about 0 points. Larger gains show up in generative, sampled reasoning (GSM8K) and in chat preference. I found one documented case where a same-family ensemble matched a larger sibling: Llama2-13B with 15 sampled-and-voted answers matched Llama2-70B on **GSM8K**. Even there, on **MMLU** the 40-sample 13B ensemble (0.51) stayed below the single 70B (0.55). I found no source in which a logit ensemble of small same-family models matches the larger sibling at equal total parameters on knowledge-heavy multiple-choice benchmarks.

### Cited Findings
- **LLM-Blender** (arXiv 2306.02561, Jun 2023): ranks the outputs of several open LLMs pairwise (PairRanker) and fuses the top ones (GenFuser). It "significantly outperform[s] individual LLMs" on the MixInstruct instruction-following benchmark. This is output-level ensembling of generations, not logit averaging. — [HF papers: 2306.02561](https://huggingface.co/papers/2306.02561)
- **More Agents Is All You Need** (arXiv 2402.05120, Feb 2024): accuracy rises with the number of sampled agents under sampling-and-voting, and "the degree of enhancement is correlated to the task difficulty." — [HF papers: 2402.05120](https://huggingface.co/papers/2402.05120)
  - (via search summary) GSM8K: with 15 samples, Llama2-13B is "comparable" to Llama2-70B. Llama2-70B and GPT-3.5-Turbo reach their stronger counterparts at 15–20 samples. The main table uses 40 samples: GSM8K Llama2-13B 0.35→0.59 and Llama2-70B 0.54→0.74; MMLU Llama2-13B 0.42→0.51 and Llama2-70B 0.55→0.60. The search summarizer flagged that it inferred the column mapping from garbled extracted text. — [arXiv 2402.05120 (html)](https://arxiv.org/html/2402.05120v1); [The Decoder coverage](https://the-decoder.com/?p=11829)
- **Are More LLM Calls All You Need?** (arXiv 2403.02419, Mar 2024, NeurIPS 2024): with Vote and Filter-Vote, accuracy can rise and then fall as the number of LM calls grows. The proposed reason: more calls help on "easy" queries and hurt on "hard" ones, so a task that mixes both gives a non-monotone curve. (via search summary) — [arXiv 2403.02419](https://arxiv.org/abs/2403.02419v1); [NeurIPS poster](https://neurips.cc/virtual/2024/poster/93777)
- **PackLLM** (arXiv 2404.11531, Apr 2024): weights each LLM's logits by how well the model fits the prompt, choosing weights that minimize perplexity on the prompt. Reported gains: **+1.89 accuracy points** over test-time fusion baselines across 25 tasks (a secondary summary gives 1.72–1.89), and +3.92–11.94 points over learning-based fusion when new LLMs are added. Over 100 LLMs were tested. (via search summary) — [arXiv 2404.11531](https://arxiv.org/abs/2404.11531v1); [code](https://github.com/cmavro/packllm)
- **DeePEn** (arXiv 2404.12715, Apr 2024): averages the probability distributions of heterogeneous LLMs in a shared relative-representation space at each decoding step. Table 1 (via search snippet): top-4 averaged ensemble MMLU **65.09 (+1.84)**, ARC-C **78.70 (+2.89)**; adaptive variant MMLU 65.25 (+2.00), ARC-C 79.15 (+3.34); top-2 ensemble +1.43 MMLU and +1.71 ARC-C. The snippet does not state which baseline the deltas are measured from (most likely the best single member). — [arXiv 2404.12715](https://arxiv.org/pdf/2404.12715)
- **GaC** (arXiv 2406.12585, Jun 2024): treats each generated token as a classification and averages the probability vectors of state-of-the-art LLMs. It reports breaking "the existing community performance ceiling" on exam, math and reasoning benchmarks, and finds that ensembling only the key tokens is both better and faster. — [HF papers: 2406.12585](https://huggingface.co/papers/2406.12585)
- **UniTE / Determine-Then-Ensemble** (arXiv 2410.03777, Oct 2024, ICLR 2025): names model performance, vocabulary size and response style as the factors that decide whether an ensemble works. "Smaller performance gaps lead to greater gains"; vocabulary size matters only marginally; different reasoning styles can block ensembling. Recommended recipe: start from the best model and add only compatible next-best models. (via search summary) — [arXiv 2410.03777](https://arxiv.org/html/2410.03777v2); [ICLR slides](https://www.iclr.cc/media/iclr-2025/Slides/30354.pdf)
- **[2025] SAFE / When to Ensemble** (arXiv 2510.15346, Oct 2025): ensembling at every token "often degrades performance" in long-form generation; tokenization mismatch and consensus decide where to ensemble. — [HF papers: 2510.15346](https://huggingface.co/papers/2510.15346). (via search summary) UniTE on Qwen2.5-7B + InternLM3-8B: without CoT, +0.50 on MMLU-redux and ARC-C 88.40 (−0.17); with CoT, −3.50 on MMLU-redux and −2.30 on ARC-C. — [arXiv 2510.15346](https://arxiv.org/pdf/2510.15346v1)
- **[2025] CoRE** (arXiv 2510.13855, Oct 2025): ensemble failures come from token-level disagreement (often token misalignment) and from model-level low confidence or large disparity between models. — [HF papers: 2510.13855](https://huggingface.co/papers/2510.13855)
- **[2025] DFPE** (arXiv 2501.17479, Jan 2025): clusters models by response "fingerprints", drops weak models per subject and weights the rest. On MMLU it beats the best single model by **3% overall** and 5% at discipline level. — [HF papers: 2501.17479](https://huggingface.co/papers/2501.17479)
- **Mixture-of-Agents** (arXiv 2406.04692, Jun 2024): layered aggregation of generations. Open-source-only MoA scores 65.1% on AlpacaEval 2.0 against 57.5% for GPT-4o (chat preference, not multiple choice). — [HF papers: 2406.04692](https://huggingface.co/papers/2406.04692)
- **[2025] Rethinking MoA / Self-MoA** (arXiv 2502.00674, Feb 2025): aggregating outputs of only the single best LLM beats mixing different LLMs: +6.6% on AlpacaEval 2.0 and +3.8% on average across MMLU, CRUX and MATH. "MoA performance is rather sensitive to the quality, and mixing different LLMs often lowers the average quality." — [HF papers: 2502.00674](https://huggingface.co/papers/2502.00674)
- **Blending Is All You Need** (arXiv 2401.02994, Jan 2024): blending three chat models of 6B/13B "can rival or even surpass" ChatGPT (175B+) in 30-day A/B tests of user engagement. The metric is engagement, not benchmark accuracy. — [HF papers: 2401.02994](https://huggingface.co/papers/2401.02994)
- **[2025] EdgeJury** (arXiv 2601.00850, Dec 2025): a multi-stage ensemble of 3B–8B instruct models (generate, cross-review, synthesize) reaches 76.2% on TruthfulQA MC1 against 62.8% for a single 8B baseline. It spends several generation passes, so inference compute is not matched. — [HF papers: 2601.00850](https://huggingface.co/papers/2601.00850)
- **FuseLLM** (arXiv 2401.10491, Jan 2024): distills the output distributions of Llama-2-7B, MPT-7B and OpenLLaMA-7B into one 7B model and reports gains in reasoning, commonsense and code. The abstract gives no magnitudes. — [HF papers: 2401.10491](https://huggingface.co/papers/2401.10491)
- **Inference-compute scaling.** Large Language Monkeys (arXiv 2407.21787, Jul 2024): coverage grows log-linearly with the number of samples, but majority voting and reward models "plateau beyond several hundred samples." — [HF papers: 2407.21787](https://huggingface.co/papers/2407.21787). Compute-optimal inference (arXiv 2408.00724, Aug 2024): Llemma-7B with tree search is competitive with Llemma-34B on MATH500 at 2× fewer FLOPs. — [HF papers: 2408.00724](https://huggingface.co/papers/2408.00724)

### Inferences
- Gains of 1–3 points (DeePEn, PackLLM, DFPE) come from ensembling 7B-class models from *different* families and pretraining corpora. Three Qwen2.5-0.5B variants that share one pretraining run should gain the same or less (see Section 3).
- The "small ensemble ≈ large model" results come with three conditions: (a) generative tasks where sampling yields different reasoning paths (GSM8K), (b) much more total inference compute (15 × 13B forward passes against one 70B pass), or (c) chat preference. None applies to zero-shot log-likelihood multiple-choice scoring. There a single model is deterministic, and the only diversity available is between the members.
- The More Agents MMLU row shows the pattern to expect for E2D: on knowledge-heavy multiple choice, ensembling closes only part of the gap to a ~5× larger sibling (0.42→0.51 against 0.55, about two-thirds), and that took 40 samples of a model that is a much stronger base than a 0.5B.
- A logit average of members with unequal quality can be worse than the best member. UniTE (performance gap), Self-MoA (average quality) and SAFE/CoRE (misalignment and disagreement) all point that way. Weighting or gating members (PackLLM, DFPE) is the published remedy.

### Gaps
- I found no paper that reports a logit ensemble of small models from one family (for example 3 × 0.5B) against its larger sibling (1.5B) at equal total parameters on zero-shot multiple-choice benchmarks. This specific comparison looks unpublished; E2D's experiment would be new evidence.
- I could not get the exact per-benchmark tables for LLM-Blender, PackLLM, UniTE or GaC (arxiv.org was unreachable), so the "1–3 points" range rests on DeePEn, DFPE, the SAFE/UniTE replication and More Agents.

## 2. Scaling laws: model size vs ensemble size; diminishing returns with correlated members

### Takeaway
"Split the budget into an ensemble" beats "one bigger model" in three cases: when members are (i) trained from scratch at matched parameters or FLOPs in vision (memory-split and FLOP results), (ii) trained in a data-constrained, multi-epoch regime where variance and overfitting dominate (Kim et al. 2025; the 2026 multi-epoch scaling theory), or (iii) domain-specialized experts at matched training compute (BTM, c-BTM, SmallTalk, BTX). In each case the extra gain from more members shrinks roughly like 1/K. When members are capacity-limited and correlated, the bigger single model usually wins, and 2026 work explains why: larger models retain rare and complex knowledge that small models cannot learn even with unlimited data.

### Cited Findings
- **Memory split (vision).** Lobacheva et al., *On Power Laws in Deep Ensembles* (arXiv 2007.08483, NeurIPS 2020): calibrated NLL follows power laws in both ensemble size and member size. "One large network may perform worse than an ensemble of several medium-size networks with the same total number of parameters." The fitted laws predict the best memory split from a few trained networks. (via search summary) — [arXiv 2007.08483](https://arxiv.org/abs/2007.08483); [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/191595dc11b4d6e54f01504e3aa92f96-Abstract.html)
- In the earlier paper by Chirkova, Lobacheva et al. (arXiv 2005.07292), one WideResNet-28-10 reaches 80.6% on CIFAR-100 and an ensemble of 16 thinner WideResNets reaches 82.52%. (via search summary) — [arXiv 2005.07292](https://arxiv.org/abs/2005.07292)
- **FLOP-matched (vision).** Kondratyuk et al., *When Ensembling Smaller Models is More Efficient than Single Large Models* (arXiv 2005.00570, May 2020): on CIFAR-10 and ImageNet, ensembles beat single models with higher accuracy *and* fewer total FLOPs, and "this gap in improvement widens as models become large." (via search summary) — [arXiv 2005.00570](https://arxiv.org/abs/2005.00570)
- **Counterpoint.** Abe et al., *Deep Ensembles Work, But Are They Necessary?* (arXiv 2202.06985, Feb 2022): ensembles "can often match the performance of individual larger models," but their gains in accuracy, uncertainty and robustness "can be replicated by a (larger) single model." Ensemble diversity is "highly correlated with the relative improvement of a single larger model." — [HF papers: 2202.06985](https://huggingface.co/papers/2202.06985)
- **[2025] Pre-training under infinite compute** (Kim, Kotha, Liang, Hashimoto; arXiv 2509.14786, Sep 2025; ICLR 2026 oral). Setting: fixed data, unlimited compute; the headline asymptote is at 200M tokens. Findings:
  - Ensembling independently trained models "achieves a significantly lower loss asymptote than the regularized recipe" of scaling one model's parameters.
  - Combining epoching, regularization, parameter scaling and ensemble scaling reaches the baseline's loss with **5.17× less data**.
  - Distilling an 8-member ensemble into a student 8× smaller **retains 83%** of the ensembling benefit.
  - The gains carry over to downstream tasks: +9% on pre-training evals.
  - [HF papers: 2509.14786](https://huggingface.co/papers/2509.14786)
- From the same paper, via search summary: an ensemble has K members of N parameters each and is counted as N×K total parameters. Loss against member count K fits a power law with exponent ≈1, which reaches a better asymptote than scaling N. — [arXiv 2509.14786](https://arxiv.org/html/2509.14786v1)
- **[2026] A Scaling Theory of Multi-Epoch Pretraining: Late-Time Overfitting and Ensembling** (arXiv 2611.03590, Nov 2026). In language-model experiments on FineWeb:
  - Logit averaging "reduces late-training deterioration, delays optimal stopping, and can outperform wider or deeper single models at matched parameter-token budgets over a common training horizon."
  - Theory: ensembling reduces the *prediction variance* behind late-time error growth. At fixed data, ensemble size should grow with compute at least as fast as training time per member.
  - [HF papers: 2611.03590](https://huggingface.co/papers/2611.03590)
- **[2026] Why Larger Models Learn More** (arXiv 2605.29548, May 2026): a larger model learns parts of the data distribution that a smaller model fails to learn "even with infinite training data." The cause is competition for neurons: small models give their capacity to frequent or simple tasks and fail on rare or complex ones. In OLMo models from 4M to 4B parameters, "only the larger OLMo models learn the infrequent and complex tasks." — [HF papers: 2605.29548](https://huggingface.co/papers/2605.29548)
- **[2025/2026] Model Merging Scaling Laws** (arXiv 2509.24244; HF lists it as 2026-05-11): cross-entropy after merging follows a compact power law. The floor drops as the base model grows, and gains from adding experts shrink "roughly as 1/k"; "most gains arrive early." The floor and tail depend on the base model and on how diverse the domains are. — [HF papers: 2509.24244](https://huggingface.co/papers/2509.24244)
- **Embarrassingly parallel expert LMs at matched training compute:**
  - BTM (arXiv 2208.03306, Aug 2022): beats GPT-style transformers in perplexity "when controlling for training cost." A 64-domain, 22.4B-parameter ensemble "performs as well as a Transformer LM trained with 2.5 times more compute," and the "gains grow with the number of domains." — [HF papers: 2208.03306](https://huggingface.co/papers/2208.03306)
  - c-BTM (arXiv 2303.14177, Mar 2023): beats dense baselines on perplexity and few-shot tasks; performance "improves with the number of experts and size of training data." — [HF papers: 2303.14177](https://huggingface.co/papers/2303.14177)
  - BTX (arXiv 2403.07816, Mar 2024): merging expert feed-forward layers into MoE layers and then fine-tuning the router "achieves the best accuracy-efficiency tradeoff." — [HF papers: 2403.07816](https://huggingface.co/papers/2403.07816)
- SmallTalk LM (*No Need to Talk*, arXiv 2410.03529, Oct 2024, ICLR 2025): an asynchronous mixture of LMs reaches lower perplexity than dense baselines "for the same total training FLOPs and an almost identical inference cost." A 335M model with 32 experts reaches perplexity 9.07 against 9.1 for a 1.3B dense model, and the mixture beats the dense baseline on 75% of downstream tasks. (via search summary) — [Apple ML research](https://machinelearning.apple.com/research/no-need-to-talk); [arXiv 2410.03529](https://arxiv.org/abs/2410.03529)
- [2025] HDEE (arXiv 2502.19385, Feb 2025): at equal compute, ensembles of experts that differ in size and training steps reach the lowest perplexity in 20 of 21 domains. The paper states that embarrassingly parallel ensembles of small experts "has been shown to outperform large dense models trained in traditional centralized settings." — [HF papers: 2502.19385](https://huggingface.co/papers/2502.19385)
- DiPaCo (arXiv 2403.10616, Mar 2024): picking one of 256 paths of 150M parameters each beats a 1B dense transformer on C4 "for the same amount of training steps but less wall-clock time." — [HF papers: 2403.10616](https://huggingface.co/papers/2403.10616)

### Inferences
- **Diminishing returns at K=3.** The member-count law (exponent ≈1, Kim et al.) and the merging law (∝1/k) imply a 3-member ensemble already gets about 2/3 of its K→∞ reduction in excess loss. More members of the same kind add little. The asymptote is set by how *correlated* the members are. A standard identity makes this concrete: averaging K predictors with variance σ² and pairwise correlation ρ leaves ρσ² + (1−ρ)σ²/K. Members that share pretraining have high ρ, so most of the error cannot be averaged away.
- **Why the published wins do not carry over to E2D's 0.5B→1.5B comparison.** Ensembling reduces *variance* (2611.03590), and it pays off when members overfit or are data-limited (Kim et al.: 200M tokens, many epochs). Qwen2.5-0.5B is the opposite case. It was pretrained on up to 18T tokens, roughly 37,000 tokens per parameter if it saw all of them (assumption; see Section 4). So it is capacity-limited and its error is dominated by bias. 2605.29548 says a larger model's edge in that regime is rare and complex knowledge, which averaging three small models that learned the same frequent knowledge cannot recover. MMLU, ARC-C and HellaSwag are exactly the tasks where the 0.5B→1.5B gap is largest (Section 4).
- **The project's earlier from-scratch results match the literature.** At small budgets a compute-optimal single model beat the compositions. At K=8 an MoE composition (BTX) won. BTM's gains "grow with the number of domains"; c-BTM improves with the number of experts; Kondratyuk's gap "widens as models become large." The literature's wins for compositions are at matched *training* compute with specialized experts, not at matched parameters against an already well-trained dense model.

### Gaps
- No LM scaling law found that directly models ensemble size × member size × tokens per parameter in the heavily over-trained regime (more than 10k tokens per parameter) where Qwen2.5 small models sit. The Kim et al. and 2611.03590 laws are for the data-limited, multi-epoch regime.
- The fitted constants (exponents, asymptotes) of Kim et al. and of 2509.24244 were not read from the PDFs.
- Exact FLOP and accuracy tables of Kondratyuk et al. were not retrieved.

## 3. Member diversity: how much do different data or domains, and base vs instruct vs code, matter?

### Takeaway
Diversity helps only if it comes from **real specialization on different data** *and* member quality stays roughly equal. Random-split or same-data ensembles gain little (BTM, c-BTM). Weaker or stylistically incompatible members dilute the ensemble (UniTE, Self-MoA). In high-capacity networks, chasing diversity at the cost of member quality hurts (Pathologies). For E2D's trio: **Instruct** shares Base's pretraining and differs by a small SFT/RL delta, and it scores *lower* than Base on zero-shot log-likelihood multiple choice. **Coder** is the only member with substantially different training data (5.5T+ code-heavy tokens). Its expertise barely overlaps the ten target benchmarks.

### Cited Findings
- BTM: the method "require[s] expert domain specialization; LM ensembles with random data splits do not perform well." — [HF papers: 2208.03306](https://huggingface.co/papers/2208.03306)
- c-BTM: "specializing experts to meaningful clusters is key to these gains." — [HF papers: 2303.14177](https://huggingface.co/papers/2303.14177)
- Pathologies of Predictive Diversity in Deep Ensembles (arXiv 2302.00704, Feb 2023): across about 600 classification ensembles, interventions that trade member accuracy for diversity help *small* networks but "harm the performance of the large neural network ensembles." Across over 1,000 ensembles, "the performance benefits of diverse architectures/training procedures are easily dwarfed by the benefits of simply using higher-capacity models." — [HF papers: 2302.00704](https://huggingface.co/papers/2302.00704)
- [2025] Self-MoA (arXiv 2502.00674): output quality matters more than diversity, and "mixing different LLMs often lowers the average quality." The paper also identifies the scenarios where mixing does help. — [HF papers: 2502.00674](https://huggingface.co/papers/2502.00674)
- UniTE (arXiv 2410.03777): smaller performance gaps give greater ensemble gains; different reasoning or response styles can block ensembling even when performance and vocabulary match. (via search summary) — [arXiv 2410.03777](https://arxiv.org/html/2410.03777v2)
- [2025] DFPE (arXiv 2501.17479): the MMLU gains come from clustering by fingerprint (diversity) *plus* filtering out underperforming models per subject (quality). — [HF papers: 2501.17479](https://huggingface.co/papers/2501.17479)
- [2025/2026] Model Merging Scaling Laws (arXiv 2509.24244): the merging floor and tail are linked to "the diversity across domains." — [HF papers: 2509.24244](https://huggingface.co/papers/2509.24244)
- DARE / "Language Models are Super Mario" (arXiv 2311.03099, Nov 2023):
  - SFT delta parameters are "typically small, often within 0.005" and up to 99% can be dropped; continued pre-training gives deltas of "around 0.03."
  - "SFT merely stimulates the abilities via delta parameters rather than injecting new abilities into LMs."
  - [HF papers: 2311.03099](https://huggingface.co/papers/2311.03099)
- Qwen2.5 training facts:
  - Pre-training data was expanded "to a maximum of 18 trillion tokens." — [Qwen2.5-LLM blog (source in QwenLM/qwenlm.github.io)](https://qwenlm.github.io/blog/qwen2.5-llm/)
  - Post-training uses over 1M SFT samples plus multistage RL. — [HF papers: 2412.15115](https://huggingface.co/papers/2412.15115)
  - Qwen2.5-Coder is "built upon the Qwen2.5 architecture and continues pretrained on a vast corpus of over 5.5 trillion tokens." The v1 abstract names only the 1.5B and 7B Coder models. — [HF papers: 2409.12186](https://huggingface.co/papers/2409.12186)
- Instruct is weaker than Base on zero-shot log-likelihood multiple choice (SmolLM2 model cards, lighteval, zero-shot):

  | Benchmark | Qwen2.5-0.5B Base | Qwen2.5-0.5B-Instruct |
  |---|---|---|
  | HellaSwag | 51.2 | 48.0 |
  | ARC (average) | 45.4 | 37.3 |
  | PIQA | 69.9 | 67.2 |
  | MMLU (cloze) | 33.7 | 31.7 |

  The same holds at 1.5B: HellaSwag 66.4 vs 60.9, ARC 58.5 vs 46.2, PIQA 76.1 vs 73.2. — [SmolLM2-360M card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M); [SmolLM2-1.7B card](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B)

### Inferences
- **Instruct member.** It shares Base's pretraining, and its SFT/RL delta is small (DARE), so its errors should be highly correlated with Base's. It is also 2–8 points *worse* than Base on these log-likelihood tasks. UniTE and Self-MoA predict that an equal-weight average including it can hold back, or even lower, the Base+Coder result. Expect most of any ensemble gain to come from Base+Coder. Learned per-member weights, which E2D can reach by healing or with prompt-perplexity weights in the spirit of PackLLM, matter more than adding the member.
- **Coder member.** Its 5.5T tokens of continued pre-training give deltas large enough to count as different knowledge (DARE's continued-pretraining case). It is the real source of diversity, but on the ten targets (commonsense, science QA, reading) its specialty matters little. It may help a little on ARC or QASC reasoning (speculative). On knowledge-heavy MMLU it probably lost some general knowledge relative to Base; not verified for 0.5B.
- **To get the diversity the literature rewards,** members should specialize on *different slices of the target capability*, with roughly equal standalone quality. Examples: science/knowledge, commonsense/physical, reading/BoolQ. The project's LFM2 task-expert experiments (docs/COMPARISON.md) follow that recipe. The base/instruct/code split does not.

### Gaps
- I found no published zero-shot multiple-choice scores for Qwen2.5-Coder-0.5B on ARC, HellaSwag, MMLU, PIQA, etc., so its standalone quality on E2D's benchmarks is unknown from external sources.
- LLM-TOPLA (arXiv 2410.03953, a diversity-maximizing LLM ensemble) is not indexed on the HF papers API and its numbers were not retrieved.
- No source measures the error correlation between Qwen2.5 base, instruct and coder variants on multiple-choice tasks. The project could compute pairwise disagreement directly; this is cheap and would predict the ensemble ceiling.

## 4. Benchmarks: the gap between Qwen2.5-0.5B and Qwen2.5-1.5B that a composition must close

### Takeaway
The official few-shot gap from Qwen2.5-0.5B to 1.5B is large on exactly E2D's knowledge and reasoning tasks: **MMLU +13.4, ARC-C +19.1, HellaSwag +15.8, Winogrande +8.7**. On zero-shot log-likelihood (lighteval) the gap is +15.2 HellaSwag, +13.1 ARC (average), +6.2 PIQA, +5.2 Winogrande, and only **+2.5 CommonsenseQA** and +2.6 OpenBookQA. Typical ensemble gains of 1–3 points (Section 1) could close the gap on commonsense tasks like CSQA and OBQA, but cover under a quarter of it on MMLU, ARC-C and HellaSwag.

### Cited Findings
- Architecture, from the Qwen2.5 blog's model table:

  | Model | Params | Non-embedding params | Layers | Heads (Q / KV) | Tied embedding |
  |---|---|---|---|---|---|
  | Qwen2.5-0.5B | 0.49B | 0.36B | 24 | 14 / 2 | yes |
  | Qwen2.5-1.5B | 1.54B | 1.31B | 28 | 12 / 2 | yes |
  | Qwen2.5-3B | 3.09B | 2.77B | 36 | — | — |

  — [Qwen2.5-LLM blog](https://qwenlm.github.io/blog/qwen2.5-llm/) (read from repo source `content/blog/qwen2.5-llm/index.md` in QwenLM/qwenlm.github.io)
- Official base-model results (same blog). Shots per the blog: MMLU 5-shot, MMLU-Pro 5, MMLU-redux 5, BBH 3, ARC-C 25, TruthfulQA 0, Winogrande 5, HellaSwag 10, GSM8K 4, MATH 4, HumanEval and MBPP 0. The gap column is 1.5B minus 0.5B; the 3B column is for reference.

  | Benchmark | Qwen2.5-0.5B | Qwen2.5-1.5B | Gap | Qwen2.5-3B |
  |---|---|---|---|---|
  | MMLU | 47.5 | 60.9 | +13.4 | 65.6 |
  | MMLU-Pro | 15.7 | 28.5 | +12.8 | 34.6 |
  | MMLU-redux | 45.1 | 58.5 | +13.4 | 63.7 |
  | BBH | 20.3 | 45.1 | +24.8 | 56.3 |
  | ARC-C | 35.6 | 54.7 | +19.1 | 56.5 |
  | TruthfulQA | 40.2 | 46.6 | +6.4 | 48.9 |
  | Winogrande | 56.3 | 65.0 | +8.7 | 71.1 |
  | HellaSwag | 52.1 | 67.9 | +15.8 | 74.6 |
  | GSM8K | 41.6 | 68.5 | +26.9 | 79.1 |
  | MATH | 19.5 | 35.0 | +15.5 | 42.6 |
  | MMLU-STEM | 39.8 | 54.8 | +15.0 | 62.5 |
  | HumanEval | 30.5 | 37.2 | +6.7 | 42.1 |
  | MBPP | 39.3 | 60.2 | +20.9 | 57.1 |

  — [Qwen2.5-LLM blog](https://qwenlm.github.io/blog/qwen2.5-llm/)
- Official instruct-model results (same blog), 0.5B-Instruct → 1.5B-Instruct: MMLU-Pro 15.0 → 32.4, MMLU-redux 24.1 → 50.7, GSM8K 49.6 → 73.2, MATH 34.4 → 55.2, HumanEval 35.4 → 61.6. — [Qwen2.5-LLM blog](https://qwenlm.github.io/blog/qwen2.5-llm/)
- Zero-shot log-likelihood results with lighteval, from the SmolLM2 model cards. The 0.5B column comes from the SmolLM2-360M card and the 1.5B column from the SmolLM2-1.7B card.

  | Benchmark | Qwen2.5-0.5B | Qwen2.5-1.5B | Gap |
  |---|---|---|---|
  | HellaSwag | 51.2 | 66.4 | +15.2 |
  | ARC (average) | 45.4 | 58.5 | +13.1 |
  | PIQA | 69.9 | 76.1 | +6.2 |
  | CommonsenseQA | 31.6 | 34.1 | +2.5 |
  | Winogrande | 54.1 | 59.3 | +5.2 |
  | OpenBookQA | 37.4 | 40.0 | +2.6 |
  | TriviaQA | 4.3 | 20.9 | +16.6 |
  | GSM8K (5-shot) | 33.4 | 61.3 | +27.9 |

  The MMLU variants differ between the two cards (MMLU cloze 33.7 for 0.5B; MMLU-Pro MCF 13.7 for 1.5B), so they are not comparable. — [SmolLM2-360M card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M); [SmolLM2-1.7B card](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B)
- **Project-internal measurements** (not external evidence; this repo's protocol: zero-shot log-likelihood, 500 items per task, ARC-C and HellaSwag acc_norm).
  - Six trained-on tasks (`docs/COMPARISON.md`): Qwen2.5-1.5B scores ARC-C 43.6, ARC-E 75.0, WinoGrande 65.4, BoolQ 73.2, MMLU 61.8, HellaSwag 60.2; mean 63.2.
  - Held-out tasks (`.auto/results/full_ho-qwen15.json`, acc): CSQA 55.8, SIQA 46.4, QASC 41.4, PIQA 77.0.

### Inferences
- **Composition and parameter budget.** 3 × 0.49B = 1.47B total parameters, but only 3 × 0.36B = **1.08B non-embedding**, against 1.31B for the dense 1.5B. About 0.39B of the composition is three copies of near-identical tied embeddings. If E2D's merged model reaches 1.5–1.9B by keeping per-member blocks and embeddings, its "effective" capacity in the transformer blocks is likely ~18% *below* Qwen2.5-1.5B even though its total parameter count is equal or larger. Each member is also narrower: hidden size implied by 14 heads in 0.5B vs 12 heads in 1.5B; I did not verify head dimensions.
- **Pre-training compute inherited.** This is an estimate assuming every size saw the full 18T tokens, which the blog states only as a *maximum*, and using C ≈ 6·N_non-emb·D:

  | Component | Estimate |
  |---|---|
  | Qwen2.5-0.5B pre-training | ≈ 6 × 0.36e9 × 18e12 ≈ 3.9e22 FLOPs |
  | Coder continued pre-training (+5.5T tokens) | ≈ 1.2e22 FLOPs |
  | Instruct post-training | negligible |
  | **Composition total** (Instruct and Coder branch from Base, so Base's pre-training is shared, not tripled) | **≈ 5.1e22 FLOPs** |
  | Qwen2.5-1.5B pre-training | ≈ 6 × 1.31e9 × 18e12 ≈ 1.4e23 FLOPs |

  So the composition inherits roughly **35–40%** of the dense model's pre-training compute. This is a structural handicap that no merge trick removes; only healing compute can make it up.
- **Per-benchmark outlook at initialization (no healing),** given ensemble gains of 1–3 points:
  - **Clear loss:** MMLU, ARC-C, HellaSwag. The official gap is 13–19 points; the zero-shot gap is 13–15 points.
  - **Likely loss:** Winogrande and PIQA, with gaps of 5–9 and about 6 points.
  - **Competitive:** CommonsenseQA and OpenBookQA-like tasks, with gaps of about 2.5 points.
  - **Unknown:** BoolQ, SIQA, QASC, ARC-E. No 0.5B-vs-1.5B numbers were found externally; the project's own 0.5B runs would settle them.

### Gaps
- I found no official 0.5B-vs-1.5B numbers for BoolQ, SIQA, QASC, ARC-E or (zero-shot) MMLU on one protocol. The Qwen tech report (arXiv 2412.15115) tables could not be opened, so I used the blog, whose base table matches the blog's stated few-shot settings.
- I did not check whether the project already has Qwen2.5-0.5B, 0.5B-Instruct and Coder-0.5B scores on its 10-benchmark protocol. Those, plus their logit-ensemble score, would give the exact gap.
- The per-size pre-training token counts for Qwen2.5-0.5B and 1.5B are not published in the sources read, so the compute ratio above is an estimate under assumptions.

## 5. Honest conclusion: what outcome to expect, and which framing gives E2D a fair and meaningful win

### Takeaway
**Expected outcome:** at initialization (the exact logit ensemble), 3 × Qwen2.5-0.5B (Base, Instruct, Coder) should beat its best member by about 0–3 points on average and lose to Qwen2.5-1.5B by several points on the ten-benchmark mean. The losses concentrate on MMLU, ARC-C and HellaSwag, with possible ties on CSQA-like tasks. Matching the 1.5B would take healing compute that is a meaningful fraction of the 1.5B's extra pre-training, or targeted task data, which changes what is being compared. E2D's fair wins are framed around **training cost, parallelism and reuse of existing checkpoints**, not equal parameters against a fully pretrained sibling.

### Cited Findings
- Published compositions beat dense models at **matched training compute or wall-clock**, not matched parameters against an already well-trained dense model:
  - BTM: equal to a Transformer trained with 2.5× more compute. — [HF papers: 2208.03306](https://huggingface.co/papers/2208.03306)
  - c-BTM. — [HF papers: 2303.14177](https://huggingface.co/papers/2303.14177)
  - SmallTalk LM: same training FLOPs, 75% of downstream tasks won. — [Apple ML research](https://machinelearning.apple.com/research/no-need-to-talk)
  - DiPaCo: less wall-clock. — [HF papers: 2403.10616](https://huggingface.co/papers/2403.10616)
  - [2025] HDEE. — [HF papers: 2502.19385](https://huggingface.co/papers/2502.19385)
  - BTX. — [HF papers: 2403.07816](https://huggingface.co/papers/2403.07816)
- Ensembles beat bigger single models at matched parameters mainly in the **data-limited, multi-epoch** regime:
  - [2025] Kim et al., 2509.14786. — [HF papers: 2509.14786](https://huggingface.co/papers/2509.14786)
  - [2026] 2611.03590. — [HF papers: 2611.03590](https://huggingface.co/papers/2611.03590)
- An ensemble's benefit can be compressed into one smaller dense model by distillation: 83% retained in an 8× smaller student (Kim et al.). This is the closest published analogue of E2D's "ensemble → dense + healing." — [HF papers: 2509.14786](https://huggingface.co/papers/2509.14786)
- A larger single model's advantage on rare and complex knowledge is structural, not a matter of tokens. — [2026] [HF papers: 2605.29548](https://huggingface.co/papers/2605.29548)
- Its improvements, uncertainty quality and robustness included, can be replicated by a larger single model. — [HF papers: 2202.06985](https://huggingface.co/papers/2202.06985)

### Inferences
**What to expect, by condition:**

| Condition | Expectation |
|---|---|
| **Members, as now** (Base + Instruct + Coder, one pretraining run) | Highly correlated, unequal quality. Expect a small ensemble gain; Instruct may dilute. Biggest lever: learned per-member weights or routing, not more members. |
| **Members, diversified** (specialists on different slices of the target distribution, equal quality) | Larger ensemble gain, consistent with BTM, c-BTM and DFPE. Still unlikely to recover the 1.5B's rare-knowledge advantage on MMLU. |
| **Number of members K** | Returns ~1/K for same-kind members. K=3 sits early on the curve, so the asymptote, set by correlation, binds. The literature and the project's own K=8 BTX result say compositions win more as K and specialization grow, at matched training compute. |
| **Healing budget** | Small healing (well under 1% of the ~1e23-FLOP compute gap, i.e. a few billion tokens) can fix merge damage and learn weights, but cannot buy the 1.5B's missing pre-training. Healing on benchmark training splits raises scores but is not comparable to a base 1.5B evaluated zero-shot. The project already flags this caveat for its LFM2 task experts in `docs/COMPARISON.md`. |
| **Task type** | Best odds on commonsense multiple choice with small 0.5B→1.5B gaps (CSQA, OBQA-like; maybe SIQA, PIQA). Worst odds on knowledge-heavy MMLU and on ARC-C and HellaSwag. Generative reasoning with sampling (GSM8K) is where ensembles help most, but that is outside the ten log-likelihood benchmarks. |

**Framings that give E2D a fair and meaningful win:**

1. **Equal training compute, from scratch, parallel and communication-free.** Train K small members independently, compose, heal; compare with a dense model of the same total size trained with the same total FLOPs, and also with the compute-optimal single model. This is where BTM, c-BTM, SmallTalk, HDEE and BTX show wins and where the project's K=8 BTX result already won. Report the win curve as a function of K and specialization.
2. **Equal wall-clock or no interconnect.** With K workers and no communication, E2D trains K members in the time one member takes. Compare against a dense model trained for the same wall-clock on the same hardware, which is bandwidth-limited (DiPaCo and BTM framing). This is E2D's clearest advantage and fits its parallel, communication-free design.
3. **Reuse of existing checkpoints at equal *added* compute.** With 3 × 0.5B as given, compare E2D-healed against the best alternative use of the same assets and the same healing tokens:
   - (a) the best single member continued-trained with those tokens,
   - (b) the plain logit ensemble (3× inference cost),
   - (c) weight merging at 0.5B (TIES/DARE),
   - (d) a BTX-style upcycled MoE,
   - (e) distilling the ensemble into one 0.5B (Kim et al.'s 83%-retention analogue).

   Report Qwen2.5-1.5B only as an *upper reference*, with a **gap-closure ratio** per task: (E2D − best member) / (1.5B − best member). Report also the ~35–40% inherited pre-training compute, so readers see the 1.5B had roughly 2.5–3× more.
4. **Data-limited regime.** If E2D can be framed as "fixed data, more compute," Kim et al. and 2611.03590 predict that ensemble-like compositions beat a single larger model at matched parameters. A from-scratch experiment at small token budgets with multiple epochs would test this directly.
5. **Avoid:** headline claims of "3 × 0.5B ≈ 1.5B at equal parameters" based on the zero-shot ten-benchmark mean without healing. The evidence predicts a loss. Healing on benchmark training splits is a confound unless the 1.5B gets the same fine-tuning.

### Gaps
- No primary source tests E2D's exact setup: composing pretrained same-family small checkpoints into one dense model, healing it, and comparing with the larger sibling. The expected numbers above are inferences from adjacent evidence.
- Healing-budget scaling for merged or composed models (how many tokens to close X% of the gap) is not covered by any source found. Kim et al.'s distillation retention is the nearest data point, in a different regime.
- Access limits in this session: arxiv.org, export.arxiv.org, api.semanticscholar.org and qwenlm.github.io were blocked. Paper content came from the Hugging Face papers API (abstracts), web-search summaries (marked "via search summary") and the Qwen blog's GitHub source. Several exact tables could not be verified: More Agents, PackLLM, UniTE, Kondratyuk, Lobacheva, and the Qwen2.5 tech report. Allowing arxiv.org would let a follow-up check those numbers.
