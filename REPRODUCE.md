# Reproducing the results

Everything runs on CPU, except the pretrained-model experiments, which need a GPU (Kaggle 2×T4 was used).
The tested setup is Python 3.13, torch 2.15 and numpy 2.5 (`pip install -r requirements.txt`).

## 0. Tests (exactness of the merge)
```
python -m pytest tests/test_merge.py -q
```
These tests check that the following merges reproduce the logit ensemble exactly:
- the flat merge;
- the hierarchical merge;
- the low-rank (bus) connectors at initialisation;
- every topology at initialisation;
- the heterogeneous-width merge.

## 1. Corpus
The corpus is byte-level and built from the CPython standard library. Each file goes to train or val by hash, and each
train file is tagged with a domain (its top-level package). It is built automatically on the first run, from
`--data_glob` (default `/usr/lib/python3.13/**/*.py`) into `data/`.

The data-limited subsets keep every n-th train file, with the same val set:
```
python scripts/make_subcorpus.py data data_s8 8      # also data_s2 / data_s4
```

## 2. Core equal-FLOP table (paper Table `tab:when`, d=32, K=8)
```
C="--K 8 --d 32 --L 4 --h 1 --T 800 --H 300"
python scripts/run_experiment.py --name core  $C --shared_io --methods ens,moe_flop,btx@x64,small_flop --seed 0
python scripts/run_experiment.py --name e2d   $C --freeze_emb --freeze_head --methods hier@1200-0 --seed 0
```

| Method | Meaning |
|---|---|
| `moe_flop` | the top-2 MoE trained jointly from scratch for the whole FLOP budget |
| `btx@x64` | BTX upcycling of the K experts, fine-tuned with an equal-FLOP number of steps |
| `small_flop` | one expert-sized model trained for the whole budget |
| `hier@1200-0` | hierarchical E2D: pairs, then all, with frozen (fixed) interfaces |

Each run writes `results/<name>/res.json` (learning curves plus final val bpb) and `results/<name>/log.txt`.
A run skips methods that are already in its `res.json`, so it can be restarted safely.

Other settings in the table:
- data-limited rows: add `--data_dir data_s8` (or `data_s2` / `data_s4`);
- d=64 rows: `--d 64 --h 2 --T 1500 --H 600`;
- seeds: `--seed 1`, `--seed 2`.

## 3. Topology (degree rule, buses)
The `topo_*` methods are in `scripts/run_experiment.py`. Graph definitions are in `e2d/merge.py` (`topology`, `topo_mask`).

Fits and figures:
- `analysis/local_law.py`
- `analysis/fig_topology.py`

The staged shell scripts that produced each section are in `scripts/stages/`. The full list is `scripts/reproduce_all.sh`.

## 4. Kaggle kernels
The generators write `scripts/kaggle/kernels/<slug>/`. That directory is gitignored because it contains the account
name. Push a kernel with `kaggle kernels push -p scripts/kaggle/kernels/<slug>`.

| Generator | What it builds |
|---|---|
| `make_cpu_kernels.py` | CPU stages (s99–s106: joint-MoE control, corpus sweep, seeds) |
| `make_sft_kernels.py` | task experts from one base + soup/BTX + evaluation (`--mtl` for the multi-task control, `--sfx _x` for held-out tasks) |
| `make_q3b_kernel.py` | the second round on Qwen3-0.6B-Base |
| `make_ta_cpu_kernels.py` | task-arithmetic merges (CPU) |

Each kernel prints its result lines as `RESJSON <name> <json>`. The parsed results are kept in `results/kaggle/*.json`.

## 5. HRM-Text-1B suite
```
python scripts/gpu/evaluate.py <model or .pt spec> --limit 500 \
  --tasks arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag --out x.eval.json
```
The evaluation is 0-shot log-likelihood. The paper reports `acc_norm` for ARC-C and HellaSwag, and `acc` for the other
tasks. Note that `--limit 500` takes the first 500 test items of each task, so for MMLU it covers only the first subjects.
