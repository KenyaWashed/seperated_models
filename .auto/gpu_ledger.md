# Kaggle GPU Ledger (branch `new_approach`)

- **Verified Quota Readout** (`kapi.py quota` via Kaggle MCP at `2026-12-18T14:16Z` — **FINAL**):
  - `total_time_allowed`: `108000s` (`30.00h`)
  - `time_used`: `106488.800s` (`29.58h`)
  - **Remaining**: `1511.200s` (`0.42 GPU h`, < 0.70h threshold; stop GPU submissions cleanly)
  - `quota_refresh_time`: `2026-12-19T00:00:00Z`
- CPU-only kernels (`enable_gpu: False`) consume 0 GPU hours.

| Kernel | Purpose | Start (UTC) | End (UTC) | GPU h | Status | Result JSON |
|---|---|---|---|---|---|---|
| `kdtr1511/e2d12b-x` | Light 150-step LoRA branches (prior session) | 2026-12-15 | 2026-12-15 | ~0.5 | complete | `—` |
| `kdtr1511/e2d-gpu-ord1` | Order 1: LFM2-1.2B r64 1500 steps + HRM eval (vis+hid) | 2026-12-17T08:14Z | 2026-12-17T10:06Z | ~1.9 | complete | `results/e2d12b/e2d-gpu-ord1.json` |
| `kdtr1511/e2d-gpu-scale-k` | Scaling Probe Axis A: K={2,3,4,6,8} 300-step branches + cosine stats | 2026-12-17T08:14Z | 2026-12-17T09:18Z | ~1.1 | complete | `results/e2d12b/e2d-gpu-scale-k.json` |
| `kdtr1511/e2d-gpu-scale-size` | Scaling Probe Axis B: LFM2.5-{230M,350M}, LFM2-700M 300-step branches | 2026-12-17T09:19Z | 2026-12-17T10:06Z | ~0.8 | complete | `results/e2d12b/e2d-gpu-scale-size.json` |
| `kdtr1511/e2d-gpu-ord2` | Order 2: KnOTS, WUDI, OrthoMerge, reading@500 TA on HRM suite | 2026-12-17T10:08Z | 2026-12-18T02:15Z | ~0.8 | complete | `results/e2d12b/e2d-gpu-ord2.json` |
| `kdtr1511/e2d-gpu-ord3` | Order 3: CUDA ensemble distillation (600 steps) + HRM suite | 2026-12-17T10:08Z | 2026-12-18T02:15Z | ~0.8 | complete | `results/e2d12b/e2d-gpu-ord3.json` |
| `kdtr1511/e2d-gpu-scale-moe` | Scaling Probe Axis C: Dense TA vs BTX-MoE top-2 at K={3,4,6} | 2026-12-18T02:45Z | 2026-12-18T04:05Z | ~1.3 | complete | `results/e2d12b/e2d-gpu-scale-moe.json` |
| `kdtr1511/e2d-gpu-scale-26b` | Scaling Probe Axis B upper: LFM2.5-1.2B-Base & LFM2.5-2.6B (300 steps) | 2026-12-18T02:18Z | 2026-12-18T03:11Z | ~0.9 | complete | `results/e2d12b/e2d-gpu-scale-26b.json` |
| `kdtr1511/e2d-gpu-confirm-lfm25-k6` | Full-budget K=6 on LFM2.5-1.2B-Base (TA, KnOTS, WUDI) vs HRM | 2026-12-18T03:12Z | 2026-12-18T09:50Z | ~6.6 | complete | `results/e2d12b/e2d-gpu-confirm-lfm25-k6.json` |
| `kdtr1511/e2d-gpu-confirm-k6` | Full-budget K=6 on LFM2-1.2B (TA, KnOTS, WUDI 0.65/1.0) | 2026-12-18T04:06Z | 2026-12-18T10:45Z | ~6.7 | complete | `results/e2d12b/e2d-gpu-confirm-k6.json` |
| `kdtr1511/e2d-gpu-osrm-k6` | OSRM orthogonal frozen lora_A on K=6 (300 steps, LFM2-1.2B) | 2026-12-18T09:51Z | 2026-12-18T10:28Z | ~0.6 | error (k6_arc failed; 5/6 branches ok) | — |
| `kdtr1511/e2d-gpu-osrm-k6` (v2) | OSRM orthogonal frozen lora_A on K=6 + HF warmup (300 steps, LFM2-1.2B) | 2026-12-18T10:46Z | 2026-12-18T11:14Z | 0.47 | complete | `results/e2d12b/e2d-gpu-osrm-k6.json` |
