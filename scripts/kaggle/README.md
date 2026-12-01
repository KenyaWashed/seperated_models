# Running E2D on Kaggle GPUs (GPT-2-small scale)

**Quickest (manual, recommended):** use `notebooks/e2d_kaggle.ipynb` (already uploaded to the account as
`e2d-gpu-a` and `e2d-gpu-b`). Open it > Edit > Accelerator **GPU T4 x2**, Internet **On** > set `ROLE` >
**Save Version > Save & Run All**. Run `experts01` in `e2d-gpu-a` and `experts23` in `e2d-gpu-b` at the same time; then
`heal` (in a) and `dense` (in b), each with both expert outputs added via *Add Input > Your Work*.

**Experiment:** 4 experts of width 192 × 12 layers (GPT-2 BPE, context 1024), each trained independently on a
disjoint part of FineWeb-Edu. They are merged *exactly* into a 768-wide, 12-layer, 12-head model, which is GPT-2 small's
transformer shape (85M non-embedding parameters). Then the connectors are healed, and the result is compared against
(a) a dense model of the same shape trained with the **same total FLOPs** and (b) the real GPT-2 small, all with the
same evaluation code: HellaSwag (acc_norm), LAMBADA (acc, ppl) and WikiText-103 (ppl, bits/byte).

| notebook | GPUs | job | depends on |
|---|---|---|---|
| `e2d-experts-01` | T4×2 | experts 0 and 1 (one per GPU, no communication) | – |
| `e2d-experts-23` | T4×2 | experts 2 and 3 | – (run in parallel with the first) |
| `e2d-heal` | T4×2 | merge + E2D-cross healing (DDP) + eval of E2D and GPT-2 + optional HF push | both expert notebooks |
| `e2d-dense` | T4×2 | equal-FLOP dense baseline (budget computed from the experts' real token counts) + eval | both expert notebooks |

Each notebook measures its speed after 30 steps and caps its steps to fit the session (`--max_hours`, default 10.5 h).
Total: about 4 sessions ≈ 40 GPU-hours, which is about 1.3 weeks of Kaggle's 30 h/week quota (or two accounts).

## Steps
```bash
pip install kaggle                                   # needs ~/.kaggle/kaggle.json (kaggle.com > Settings > API)
python scripts/kaggle/make_kernels.py --user <kaggle-username> --hf_repo <hf-username>/e2d-gpt2s
bash scripts/kaggle/kernels/push_all.sh              # starts the two expert notebooks
kaggle kernels status <kaggle-username>/e2d-experts-01
# when both expert notebooks are "complete":
cd scripts/kaggle/kernels && kaggle kernels push -p e2d-heal && kaggle kernels push -p e2d-dense
kaggle kernels output <kaggle-username>/e2d-heal -p out/   # merged model + *.eval.json
```
In the Kaggle UI, set **Accelerator = GPU T4 x2** (with a single GPU, both experts share it and run slower), and add
the secret `HF_TOKEN` (a HuggingFace *write* token) to `e2d-heal` if you want the model pushed to the Hub.

Smoke test without a GPU (minutes, on WikiText-2): `E2D_DATASET="Salesforce/wikitext:wikitext-2-raw-v1"` with
`--preset tiny`; see `scripts/gpu/*.py`.

## Known issue: GPU notebooks pushed through the API can stay "queued"
Observed (Nov 2026): a CPU notebook pushed through the API runs at once, but GPU *batch* runs pushed through the API
stayed `queued` for hours, while the same notebook run by hand starts at once. Only 2 batch GPU sessions are allowed
per account ("Maximum batch GPU session count of 2 reached"), and queued versions hold those slots.
Workaround: open the notebook on kaggle.com > Edit > Accelerator "GPU T4 x2", Internet "On" > Save Version >
"Save & Run All". Cancel stale queued versions first (Versions tab). Status, outputs and the next notebooks can still
be driven by the API (`kaggle kernels status/output`).
Note: Kaggle CLI 2.x talks to api.kaggle.com; CLI 1.6.17 (www.kaggle.com/api/v1) works with a KGAT bearer token.

## Status (Nov 30): API-pushed GPU kernels now RUN (2x T4)
`e2d-smoke` completed end to end on 2x Tesla T4: experts at ~54k tokens/s per GPU, merge = ensemble, healing,
HellaSwag/LAMBADA/WT103 eval. After a container restart, re-point the CLI at the current proxy:
`kaggle config set -n proxy -v "$HTTPS_PROXY"`. Output *files* live on www.kaggleusercontent.com (not on the
network allowlist); read results from the kernel log instead:
`curl -s "https://www.kaggle.com/api/v1/kernels/output?userName=<user>&kernelSlug=<slug>"` (JSON field `log`).
