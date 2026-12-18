# E2D (Ensemble-to-Dense) Scaling Report — Branch `new_approach`

> Generated from committed result artifacts under [`results/e2d12b/`](file:///D:/Research/E2D/new_approach/results/e2d12b) and verified by [`analysis/fit_scaling_e2d12b.py`](file:///D:/Research/E2D/new_approach/analysis/fit_scaling_e2d12b.py).  
> **Research scope:** Base `LiquidAI/LFM2-1.2B` (`autoresearch/e2d-1.2b` queue) + `LiquidAI/LFM2.5-*` / `LFM2-700M` scaling probes across expert count $K$, base model size $P_B$, dense merge vs. Branch-Train-MiX MoE upcycling, and 2025–2026 arXiv interference-mitigation methods.

---

## 1. Executive Summary & Scaling Verdict

### How far can E2D scale while keeping >= performance?

1. **Lower Base-Capacity Floor (`>= 350M`):** E2D **collapses at 230M** (`LFM2.5-230M`: `0.6389 -> 0.6400`, `+0.0011` on the frozen 3-task light benchmark), **turns effective at 350M** (`LFM2.5-350M`: `0.6244 -> 0.6811`, `+0.0567`), and already matches `LFM2-1.2B`'s $K=3$ proxy accuracy at **700M** (`LFM2-700M`: `0.6844 -> 0.7322` vs `1.2B` `0.7389`).
2. **Upper Base-Capacity Headroom (No Ceiling Reached up to `2.6B`):** Scaling base size improves E2D log-linearly ($0.7403 + 0.0622 \ln P_B$, $R^2 = 0.9322$ across `0.23B..1.17B`). On the full 6-task HRM visible split (`500` items/task, just `300` SFT steps/branch, TA `0.5`), `LFM2.5-2.6B` jumps **`+19.60` pts** over base (`51.73 -> 71.33`), hitting **BoolQ `85.2`**, **MMLU `65.4`**, **WinoGrande `69.0`**, and **HellaSwag `62.8`**, outperforming every `300`-step `1.2B` variant tested.
3. **Expert Granularity $K$ (Gains through `K=6..8`; Cosine Interference Onset at `K >= 6`):**
   - On the `300`-step `LFM2-1.2B` light benchmark, dense Task Arithmetic (`lam=0.5`) grows log-linearly from `K=1` (`0.6944`) through `K=8` (`0.7767`), following $0.6992 + 0.0384 \ln(K)$ ($R^2 = 0.9761$).
   - **Pairwise task-vector interference jumps ~5.4x at $K \ge 6$:** mean $|\cos|$ rises from `0.000546` (`K=4`) to `0.001475` (`K=6`, max `0.011443`) and `0.002970` (`K=8`, max `0.017810`). Forcing exact `cos = 0.0` via OSRM frozen orthogonal `lora_A` keeps `K=6` TA `0.5` identical (`0.7667`) and `K=6` WUDI at `0.7778 +- 0.0096` (lower variance, 50% fewer trainable parameters).
   - Under-budget WUDI (`lam=1.0`) peaks at `K=6` (`0.7800`) and **plateaus/saturates at `K=8`** (`0.7767`), whereas full-budget `K=6` confirmation on `LFM2-1.2B` confirms a real **`+1.34` pt net gain over `K=3`** (`69.43 -> 70.77` pooled 0–999 with KnOTS). Proportional $1.5/K$ damping hurts (`-1.11` pts at `K=6`, `-2.78` pts at `K=8`), showing disjoint branches should not be attenuated by $1/K$.
4. **Dense E2D Strictly Beats BTX-MoE Upcycling (`1.17B` vs `2.78B–5.20B`):** At fixed `300`-step `K={3,4,6}` experts, dense E2D (`1.17B`, TA `0.5`) beats Branch-Train-MiX top-2 MoE (`+0.17`, `+0.87`, `+0.97` pts on HRM visible `500`) while using **2.4x–4.4x fewer total parameters**.
5. **Critical Regime Inversion (Proxy vs Full-Budget Merge Selection):** WUDI (`1.0`) wins on short `300`-step `r=16` branches (`0.7800` at `K=6`), **but collapses MMLU (`26–29%`) at full `r=64`, `1500`-step budget** on both `LFM2-1.2B` and `LFM2.5-1.2B-Base`. SVD-aligned **KnOTS** dominates at full budget, preserving multi-task subspaces and setting the peak `1.2B` score (`70.77` on `LFM2-1.2B`; `70.02` 0–999 / `70.85` 1000–1999 on `LFM2.5-1.2B-Base`).

---

## 2. Experiment Inventory & Kaggle GPU Quota Ledger

- **Weekly Kaggle GPU quota used (final verified readout via `kapi.py quota` at `2026-12-18T14:16Z`):** `106,488.800s / 108,000s` (**`29.58 / 30.00 GPU h`**), **`1,511.200s` (`0.42 GPU h`) remaining**, reset `2026-12-19T00:00:00Z`.
- All 0-GPU-h CPU evaluation kernels ran separately on Kaggle CPU workers. Full per-kernel start/end times and statuses are tracked in [`.auto/gpu_ledger.md`](file:///D:/Research/E2D/new_approach/.auto/gpu_ledger.md).

| Kernel Slug | Type | Purpose | Outcome & Artifact |
|---|---|---|---|
| `e2d-cpu-jnsp`, `e2d-cpu-ortho`, `e2d-cpu-wudi` | CPU | Light-bench tests for 2025–2026 merge rules | [`e2d-cpu-jnsp.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-jnsp.json), [`e2d-cpu-ortho.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-ortho.json), [`e2d-cpu-wudi.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-wudi.json) |
| `e2d-cpu-base-small`, `e2d-cpu-base-mid`, `e2d-cpu-eval-size` | CPU | Axis B lower base ladder (`230M`, `350M`, `700M`, `1.2B-Base`) | [`e2d-cpu-base-small.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-base-small.json), [`e2d-cpu-base-mid.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-base-mid.json), [`e2d-cpu-eval-size.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-eval-size.json) |
| `e2d-gpu-ord1`, `e2d-gpu-ord2`, `e2d-gpu-ord3` | GPU | Goal 1 Orders 1–3 (`LFM2-1.2B`, `r=64`, 1500 steps + distill) | [`e2d-gpu-ord1.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-ord1.json), [`e2d-gpu-ord2.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-ord2.json), [`e2d-gpu-ord3.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-ord3.json) |
| `e2d-gpu-scale-k` + 7 `e2d-cpu-sk-*` | GPU+CPU | Axis A: `K={2,3,4,6,8}` branches, cosine stats, TA/KnOTS/WUDI/scaled | [`e2d-gpu-scale-k.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-scale-k.json), [`e2d-cpu-sk-234-ta05.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-sk-234-ta05.json), [`e2d-cpu-sk-68-ta05.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-sk-68-ta05.json), [`e2d-cpu-sk-34-wudi.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-sk-34-wudi.json), [`e2d-cpu-sk-68-wudi.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-sk-68-wudi.json), [`e2d-cpu-sk-234-knots.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-sk-234-knots.json), [`e2d-cpu-sk-68-knots.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-sk-68-knots.json), [`e2d-cpu-sk-68-tascaled.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-sk-68-tascaled.json) |
| `e2d-gpu-scale-size`, `e2d-gpu-scale-26b` | GPU | Axis B base ladder (`230M`..`700M`, `LFM2.5-1.2B-Base`, `LFM2.5-2.6B`) | [`e2d-gpu-scale-size.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-scale-size.json), [`e2d-gpu-scale-26b.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-scale-26b.json) |
| `e2d-gpu-scale-moe` | GPU | Axis C: Dense TA `0.5` vs BTX-MoE top-2 at `K={3,4,6}` | [`e2d-gpu-scale-moe.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-scale-moe.json) |
| `e2d-gpu-confirm-k6`, `e2d-gpu-confirm-lfm25-k6` | GPU | Full-budget `K=6` confirmations (`LFM2-1.2B`, `LFM2.5-1.2B-Base`) | [`e2d-gpu-confirm-k6.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-confirm-k6.json), [`e2d-gpu-confirm-lfm25-k6.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-confirm-lfm25-k6.json) |
| `e2d-gpu-osrm-k6` (v2) + `e2d-cpu-osrm-{ta05,wudi}` | GPU+CPU | OSRM orthogonal frozen `lora_A` at `K=6` (`cos = 0.0`) | [`e2d-gpu-osrm-k6.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-gpu-osrm-k6.json), [`e2d-cpu-osrm-ta05.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-osrm-ta05.json), [`e2d-cpu-osrm-wudi.json`](file:///D:/Research/E2D/new_approach/results/e2d12b/e2d-cpu-osrm-wudi.json) |

---

## 3. Complete Results Tables

### 3.1 Goal 1 — Full-Budget Orders 1–3 on `LiquidAI/LFM2-1.2B` (`K=3`, `r=64`, 1500 steps/branch)

Evaluated on the fixed 6-task HRM-Text suite (`arc_challenge_acc_norm`, `arc_easy_acc`, `winogrande_acc`, `boolq_acc`, `mmlu_acc`, `hellaswag_acc_norm`) across `vis` (offsets 0–499) and `hid` (offsets 500–999):

| Run / Method | Split | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean | Pooled 0–999 |
|---|---|---|---|---|---|---|---|---|---|
| `LFM2-1.2B` Base (Order 1) | vis / hid | 53.2 / 56.4 | 78.8 / 80.0 | 58.6 / 57.6 | 64.2 / 64.6 | 57.0 / 53.0 | 49.8 / 51.6 | 60.27 / 60.53 | **60.40** |
| Order 1: TA `lam=0.5` | vis / hid | 67.2 / 67.6 | 87.6 / 87.6 | 69.0 / 64.2 | 82.8 / 82.8 | 54.4 / 52.0 | 57.4 / 59.8 | 69.73 / 69.00 | **69.37** |
| Order 2a: **KnOTS** | vis / hid | **68.8** / **68.6** | **88.2** / 86.0 | **69.2** / 64.8 | **84.2** / 84.0 | 54.2 / 51.8 | 56.6 / 56.8 | **70.20** / 68.67 | **69.43** |
| Order 2c: OrthoMerge | vis / hid | 67.2 / 68.2 | 88.0 / 87.2 | 69.0 / 64.2 | 82.8 / 84.0 | 54.0 / 50.8 | **58.4** / 57.6 | 69.90 / 68.67 | **69.28** |
| Order 2d: `reading@500` TA `0.5` | vis / hid | 66.2 / 68.2 | 86.8 / **87.8** | 68.8 / **65.0** | 77.2 / 76.2 | 56.0 / 52.0 | 58.0 / **60.0** | 68.83 / 68.20 | **68.52** |
| Order 2b: WUDI `1.0` | vis / hid | 68.4 / **68.6** | 87.2 / 84.4 | 67.0 / 63.4 | 83.4 / **85.2** | 51.8 / 50.4 | 55.2 / 55.0 | 68.83 / 67.83 | **68.33** |
| Order 3: Distill (600 steps) | vis / hid | 64.0 / 66.0 | 86.8 / 86.0 | 67.4 / 64.8 | 82.2 / 82.2 | **56.8** / **53.4** | **58.4** / 59.2 | 69.27 / 68.60 | **68.93** |

- **Goal 1 takeaway:** Full-budget `LFM2-1.2B` E2D lifts base accuracy by **`+9.03` pts** (`60.40 -> 69.43` with KnOTS). Ensemble distillation recovers MMLU best (`55.1` pooled) at the expense of ARC-C (`65.0`); `reading@500` loses `-6.1` pts on BoolQ (`76.7` vs `82.8`), refuting late-checkpoint overtraining on BoolQ.

### 3.2 Goal 2A — Number of Experts $K \in \{1, 2, 3, 4, 6, 8\}$ & OSRM (`LFM2-1.2B`, `300`-step `r=16`, Light Benchmark, 3 Seeds)

| $K$ | Pairwise Mean $\|\cos\|$ (Max) | TA `0.5` | KnOTS | WUDI `1.0` | TA Scaled (`1.5/K`) | OSRM (`cos=0.0`) |
|---|---|---|---|---|---|---|
| 1 (Base) | — | `0.6944 +- 0.0084` | — | — | — | — |
| 2 | `0.000936` (`0.000936`) | `0.7333 +- 0.0153` | `0.7456 +- 0.0069` | — | — | — |
| 3 | `0.000614` (`0.001017`) | `0.7389 +- 0.0069` | `0.7533 +- 0.0176` | `0.7678 +- 0.0139` | — | — |
| 4 | `0.000546` (`0.000987`) | `0.7556 +- 0.0084` | `0.7589 +- 0.0214` | `0.7722 +- 0.0184` | — | — |
| 6 | **`0.001475`** (`0.011443`) | `0.7667 +- 0.0186` | `0.7656 +- 0.0135` | **`0.7800 +- 0.0176`** | `0.7556 +- 0.0051` | TA `0.7667 +- 0.0173` / WUDI `0.7778 +- 0.0096` |
| 8 | **`0.002970`** (`0.017810`) | **`0.7767 +- 0.0133`** | **`0.7733 +- 0.0067`** | `0.7767 +- 0.0153` | `0.7489 +- 0.0150` | — |

### 3.3 Goal 2B — Base Model Size Ladder (`230M` to `2.6B`)

**Lower ladder (`300`-step `K=3` `r=16`, TA `0.5`, frozen light benchmark, 3 seeds):**

| Base Checkpoint | Params ($P_B$) | Base Score | E2D TA `0.5` Score | $\Delta$ vs Base |
|---|---|---|---|---|
| `LiquidAI/LFM2.5-230M` | `0.23B` | `0.6389 +- 0.0259` | `0.6400 +- 0.0176` | **`+0.0011`** (collapse) |
| `LiquidAI/LFM2.5-350M` | `0.35B` | `0.6244 +- 0.0444` | `0.6811 +- 0.0241` | **`+0.0567`** (onset) |
| `LiquidAI/LFM2-700M` | `0.70B` | `0.6844 +- 0.0320` | `0.7322 +- 0.0301` | **`+0.0478`** |
| `LiquidAI/LFM2-1.2B` (`K3`) | `1.17B` | `0.6944 +- 0.0084` | `0.7389 +- 0.0069` | **`+0.0445`** |

*(Baseline note: `LFM2-350M` base = `0.6211 +- 0.0212`; `LFM2.5-1.2B-Base` base = `0.7256 +- 0.0158` on the light benchmark.)*

**Upper ladder (`300`-step `K=3` `r=16`, TA `0.5`, HRM visible split `500` items/task):**

| Base Checkpoint | Params ($P_B$) | Split / Variant | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean | $\Delta$ vs Base |
|---|---|---|---|---|---|---|---|---|---|---|
| `LiquidAI/LFM2.5-1.2B-Base` | `1.17B` | Base / TA `0.5` | 49.2 / 61.4 | 77.4 / 85.2 | 57.6 / 64.2 | 72.4 / 79.2 | 56.6 / 59.2 | 52.6 / 57.8 | 60.97 / 67.83 | **`+6.87`** |
| `LiquidAI/LFM2.5-2.6B` | `2.70B` | Base / TA `0.5` | 38.8 / **61.4** | 58.8 / **84.2** | 61.4 / **69.0** | 64.8 / **85.2** | 31.2 / **65.4** | 55.4 / **62.8** | 51.73 / **71.33** | **`+19.60`** |

### 3.4 Goal 2C — Dense Merge vs. Branch-Train-MiX (BTX-MoE Top-2) (`LFM2-1.2B`, HRM Visible `500`)

| $K$ | Architecture | Total Params | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean | Dense Margin |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | **Dense TA `0.5`** | **1.17B** | 59.6 | **84.8** | **64.4** | **76.2** | **55.6** | 55.0 | **65.93** | **`+0.17`** |
| 3 | BTX-MoE top-2 (`400r`) | 2.78B | **60.8** | 84.2 | 64.2 | 74.6 | 55.4 | **55.4** | 65.77 | — |
| 4 | **Dense TA `0.5`** | **1.17B** | **60.0** | **85.0** | **63.6** | **76.4** | **58.8** | **55.2** | **66.50** | **`+0.87`** |
| 4 | BTX-MoE top-2 (`400r`) | 3.59B | 59.0 | 84.4 | 63.2 | 75.6 | 56.6 | 55.0 | 65.63 | — |
| 6 | **Dense TA `0.5`** | **1.17B** | **61.8** | **85.4** | **64.6** | **77.6** | 56.2 | **59.2** | **67.47** | **`+0.97`** |
| 6 | BTX-MoE top-2 (`400r`) | 5.20B | 59.4 | 84.8 | 63.8 | 76.2 | **58.4** | 56.4 | 66.50 | — |

### 3.5 Full-Budget `K=6` Confirmations (`r=64`, 1500 steps/branch)

| Base Model | Method | Split | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean | Pooled 0–999 |
|---|---|---|---|---|---|---|---|---|---|---|
| `LFM2-1.2B` | **KnOTS (`K=6`)** | vis / hid | **69.0 / 70.0** | **87.6 / 89.2** | 70.4 / 68.4 | 81.8 / 81.8 | **54.8 / 50.6** | 61.0 / **64.6** | **70.77 / 70.77** | **70.77** |
| `LFM2-1.2B` | TA `0.5` (`K=6`) | vis / hid | 68.2 / 69.8 | **87.6** / 87.8 | **72.8 / 68.6** | 82.2 / 82.4 | 51.6 / 49.4 | **61.8** / 62.8 | 70.70 / 70.13 | **70.42** |
| `LFM2-1.2B` | WUDI `0.65` (`K=6`) | vis / hid | 67.2 / 68.6 | 86.6 / 86.6 | 71.2 / 67.0 | 82.4 / 83.2 | 48.0 / 45.4 | 60.4 / **64.6** | 69.30 / 69.23 | **69.27** |
| `LFM2-1.2B` | WUDI `1.0` (`K=6`) | vis / hid | 61.4 / 65.2 | 79.2 / 80.4 | 66.4 / 63.8 | **84.0 / 84.2** | 26.4 / 27.8 | 59.2 / 60.8 | 62.77 / 63.30 | **63.03** |
| `LFM2.5-1.2B-Base` | **KnOTS (`K=6`)** | vis / hid | **69.2 / 69.4** | **87.4 / 87.6** | **71.6 / 68.4** | **82.8 / 85.2** | **46.2 / 44.4** | **63.6 / 64.4** | **70.13 / 69.90** | **70.02** |
| `LFM2.5-1.2B-Base` | **KnOTS (`K=6`)** | `split3` (1000–1999) | **68.0** | 86.9 | **75.3** | 82.7 | **47.9** | **64.3** | **70.85** | (0–1999: **70.43**) |
| `LFM2.5-1.2B-Base` | TA `0.5` (`K=6`) | vis / hid / `split3` | 68.0 / 68.8 / 68.0 | 87.0 / 86.2 / **87.7** | 71.6 / 68.4 / 74.9 | 82.2 / 84.0 / **83.1** | 40.0 / 38.2 / 41.9 | 62.8 / 62.6 / 64.0 | 68.60 / 68.03 / 69.94 | **68.32** (0–1999: 69.13) |
| `LFM2.5-1.2B-Base` | WUDI `0.65` (`K=6`) | vis / hid / `split3` | 68.2 / 67.0 / 69.2 | 85.2 / 84.6 / 85.2 | 68.2 / 68.0 / 71.5 | 82.2 / 83.0 / 82.7 | 27.2 / 29.4 / 29.1 | 59.6 / 61.6 / 63.1 | 65.10 / 65.60 / 66.80 | **65.35** |
| `LFM2.5-1.2B-Base` | WUDI `1.0` (`K=6`) | vis / hid / `split3` | 59.4 / 60.4 / 60.5 | 76.8 / 74.2 / 78.1 | 66.4 / 63.0 / 64.8 | 80.0 / 79.8 / 80.7 | 26.6 / 26.8 / 26.4 | 55.2 / 57.2 / 54.6 | 60.73 / 60.23 / 60.84 | **60.48** |

### 3.6 Goal 3 — New 2025–2026 arXiv Ideas Summary ([`.auto/ideas.md`](file:///D:/Research/E2D/new_approach/.auto/ideas.md))

Light-benchmark comparison against `LFM2-1.2B` `K=3` `150`-step baseline (`0.7300 +- 0.0145`, keep threshold `> 2 * max(std)`):

| Candidate / Paper | Hypothesis | Light Benchmark Score | Verdict |
|---|---|---|---|
| **WUDI-Merging** ([arXiv:2503.08099](https://arxiv.org/abs/2503.08099)) | Linear subspace least-squares interference removal | `0.7300 +- 0.0167` (`150`-step `K=3`), **`0.7800`** (`300`-step `K=6`) | Proxy winner at `K={3,4,6}`; fails at full `r=64` budget (`26–29%` MMLU) |
| **JNSP** ([arXiv:2603.26317](https://arxiv.org/abs/2603.26317)) | Joint right-singular null-space projection | `0.7311 +- 0.0158` (`150`-step `K=3`) | Discarded (within noise) |
| **OrthoMerge** ([arXiv:2602.05943](https://arxiv.org/abs/2602.05943)) | Tangent/radial hyperspherical decoupling | `0.7322 +- 0.0135` (`150`-step `K=3`), `69.28` full `K=3` | Discarded (ties TA `0.5` `69.37`) |
| **OSRM** ([arXiv:2505.22934](https://arxiv.org/abs/2505.22934)) | Partitioned QR-orthogonal frozen `lora_A` | `cos = 0.0`, `K=6` TA `0.7667 +- 0.0173`, WUDI `0.7778 +- 0.0096` | Neutral accuracy (`cos=0.0` achieved with 50% fewer trained params) |
| **Checkpoint Selection** ([arXiv:2506.14126](https://arxiv.org/abs/2506.14126)) | Early `reading@500` stops BoolQ overfit | Pooled `68.52` vs TA `69.37` (BoolQ `76.7` vs `82.8`) | Refuted (`reading` underfits at 500 steps) |
| **BTX-MoE Router SFT** | Top-2 expert MoE removes FFN interference | `65.77 / 65.63 / 66.50` vs Dense `65.93 / 66.50 / 67.47` | Dense E2D strictly wins at `2.4x–4.4x` fewer params |

---

## 4. Fitted Scaling Curves & Breakpoints

From [`analysis/fit_scaling_e2d12b.py`](file:///D:/Research/E2D/new_approach/analysis/fit_scaling_e2d12b.py) (OLS on committed JSONs):

1. **Score vs Expert Count $K$ (`LFM2-1.2B`, `300`-step `r=16`, light benchmark):**
   - **TA `0.5` ($K \in \{1,2,3,4,6,8\}$):** $\hat{S}(K) = 0.6992 + 0.0384 \ln(K)$ ($R^2 = 0.9761$)
   - **KnOTS ($K \in \{2,3,4,6,8\}$):** $\hat{S}(K) = 0.7318 + 0.0195 \ln(K)$ ($R^2 = 0.9947$)
   - **WUDI `1.0` ($K \in \{3,4,6,8\}$):** $\hat{S}(K) = 0.7574 + 0.0105 \ln(K)$ ($R^2 = 0.7371$, peaks at $K=6$)
   - **Interference Breakpoint:** Mean $|\cos|$ stays flat (`0.00055–0.00094`) through $K=4$, jumps **5.4x** across $K=4 \to 8$ (`0.000546 -> 0.002970`, max `0.017810`), explaining WUDI's $K=8$ plateau (`0.7800 -> 0.7767`).
2. **Score vs Base Size $P_B$ in Billions (`{0.23, 0.35, 0.70, 1.17}`, `300`-step TA `0.5`, light benchmark):**
   - **Lower Base Fit:** $\hat{S}(P_B) = 0.7403 + 0.0622 \ln(P_B)$ ($R^2 = 0.9322$)
   - **Capacity Threshold:** Sub-300M (`230M`) cannot absorb multi-task deltas (`+0.0011`); reliable E2D specialization emerges at `>= 350M` (`+0.0567`) and continues growing smoothly through `2.70B` (`+19.60` pts on HRM visible 500).
3. **Dense vs MoE Total Parameters ($P_{\text{tot}}$):** Increasing total params $2.4\times$ to $4.4\times$ via BTX-MoE top-2 yields **negative slope** vs Dense E2D (`-0.17` to `-0.97` pts) when holding branch strength constant.

---

## 5. Best Configuration, BoolQ Analysis & LFM Open License Compliance

### Best Configuration (`new_approach`)

- **Best 0–999 HRM-Text 1.2B Dense Model:** **`LiquidAI/LFM2-1.2B` + $K=6$ disjoint experts (`reading`, `k6_arc`, `k6_obqa_sciq`, `k4_mmlu`, `k6_wg`, `k6_hs`; LoRA `r=64`, `1500` steps/branch) + KnOTS (`09_knots.py`)**:
  - **Pooled 0–999 Mean:** **`70.77`** (`vis = 70.77`, `hid = 70.77` — zero visible-to-hidden drop; ARC-C `69.5`, ARC-E `88.4`, WG `69.4`, BoolQ `81.8`, MMLU `52.7`, HS `62.8`).
- **Strongest Commonsense / BoolQ Dense 1.2B Model:** **`LiquidAI/LFM2.5-1.2B-Base` + $K=6$ + KnOTS**:
  - **`70.02`** pooled 0–999 (`hid` **BoolQ `85.2`**, ARC-C `69.3`, ARC-E `87.5`, HS `64.0`) and **`70.85`** on `split3` (1000–1999; WG `75.3`, HS `64.3`).
- **Highest-Upside Proxy Base:** **`LiquidAI/LFM2.5-2.6B` + E2D (`300` steps TA `0.5`)** hits **`71.33`** on visible 500 (`BoolQ 85.2`, `MMLU 65.4`).

### Comparison Against Reference Baselines (`ccr-930d032e-oleun3` & `HRM-Text-1B`)

| Model | Protocol / Split | ARC-C | ARC-E | WG | BoolQ | MMLU | HS | Mean |
|---|---|---|---|---|---|---|---|---|
| `HRM-Text-1B` ([`docs/HRM_TEXT.md`](file:///D:/Research/E2D/new_approach/docs/HRM_TEXT.md)) | 0-shot visible 500 (`e2d-bench-hrm`) | 44.2 | 70.0 | 54.2 | **86.2** (`86.1` pooled ref) | 53.8 | 42.0 | **58.40** |
| `ccr-930d032e-oleun3` (`LFM2.5-1.2B` 3-expert) | Pooled reference ([`docs/MODEL_CARD.md`](file:///D:/Research/E2D/new_approach/docs/MODEL_CARD.md)) | 67.1 | 87.8 | 68.0 | 84.5 | **57.9** | 57.0 | **70.38** |
| **`LFM2-1.2B` KnOTS `K=6` (this work)** | Fixed 0–999 (`vis+hid`) | **69.5** | **88.4** | **69.4** | 81.8 | 52.7 | **62.8** | **70.77** |
| **`LFM2.5-1.2B-Base` KnOTS `K=6` (this work)** | Fixed 0–999 / `split3` (1000–1999) | 69.3 / 68.0 | 87.5 / 86.9 | 70.0 / **75.3** | 84.0 (`85.2` hid) / 82.7 | 45.3 / 47.9 | **64.0 / 64.3** | 70.02 / **70.85** |

*Note: `HRM-Text-1B` values on the 0-shot protocol are taken verbatim from [`docs/HRM_TEXT.md`](file:///D:/Research/E2D/new_approach/docs/HRM_TEXT.md) (500 visible items/task; BoolQ `86.2`, `86.1` in `ccr-930d032e-oleun3`'s pooled comparison) and `ccr-930d032e-oleun3` values from [`docs/MODEL_CARD.md`](file:///D:/Research/E2D/new_approach/docs/MODEL_CARD.md).*  
**BoolQ diagnosis:** `LFM2.5-1.2B-Base` (`KnOTS K=6`) pushes BoolQ to **`85.2` on `hid`** (`0.9` short of `86.1`) and `LFM2.5-2.6B` hits **`85.2` in just 300 steps**, whereas isolating `mmlu_aux` (`K=6`) diluted `LFM2.5-1.2B-Base`'s MMLU (`45.3` vs `57.9` when `mmlu_val` / full knowledge mixture is included).

### LFM Open License v1.0 Compliance

Per [`docs/MODEL_CARD.md`](file:///D:/Research/E2D/new_approach/docs/MODEL_CARD.md), all `LiquidAI/LFM2*` and `LiquidAI/LFM2.5*` derivatives fall under the **LFM Open License v1.0**:
- Commercial deployment requires annual revenue below USD 10,000,000 (Section 5; Qualified Non-Profit research exempt).
- Any redistribution must ship the LFM Open License, mark modified files, preserve notices (Section 4), respect Liquid AI trademark rules (Section 7), and honor training dataset licenses.
- **No model weights, adapters, or checkpoints were uploaded to Hugging Face or made public during this research run.**

---

## 6. Next 3 Recommended Steps (Post-Reset `2026-12-19T00:00:00Z`)

1. **Full-Budget `LFM2.5-2.6B` Confirmation (`r=32`, 1000–1500 steps, `KnOTS` & `TA 0.5`, `vis+hid`):** `e2d-gpu-confirm-26b` is pre-generated under `scripts/kaggle/make_research_kernels.py`; since 300 steps already hit `71.33` (BoolQ `85.2`, MMLU `65.4`), full budget is expected to clear `HRM-Text-1B` on **6/6 tasks including BoolQ**.
2. **`LFM2.5-1.2B-Base` `K=6` Hybrid (`mmlu` dev+aux + `reading_np`):** Re-run full-budget `K=6` KnOTS replacing `k4_mmlu` (`mmlu_aux` only) with `mmlu` (`mmlu_aux + mmlu_val`, matching `ccr-930d032e-oleun3`) and `reading_np` (`boolq + boolq_np`) to keep `69–75` ARC/WG/HS while recovering MMLU `>= 57` and lifting BoolQ past `86.1`.
3. **Granular $K=12$ Interference Confirmation (`boolq_np`-fixed `e2d-gpu-scale-k12`):** Run the updated `K=12` kernel and CPU evals (`TA 0.5`, `KnOTS`, `WUDI`) to pin down the exact transition from diminishing gains (`K=6..8`) to net dense merging degradation (`K >= 12`).
