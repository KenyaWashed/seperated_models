"""Kaggle kernels that score reference models with OUR evaluator (scripts/gpu/evaluate.py), one protocol for all:
HRM-Text-1B (prefix-LM scored with its context as the bidirectional prefix) and small open models.
  python scripts/kaggle/make_bench_kernels.py --user <kaggle-username> [--gpu] [--limit 500]
  cd scripts/kaggle/kernels && kaggle kernels push -p e2d-bench-hrm && kaggle kernels push -p e2d-bench-small
CPU kernels (default) do not use the weekly GPU quota and can run beside the 2 GPU sessions.
Results: JSON lines in the kernel log (and *.eval.json in the output)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--gpu", action="store_true")
p.add_argument("--limit", type=int, default=500); p.add_argument("--branch", default="ccr-930d032e-oleun3")
p.add_argument("--tasks", default="arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"); a = p.parse_args()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
GROUPS = {"e2d-bench-hrm": ["sapientinc/HRM-Text-1B"],
          "e2d-bench-small": ["Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M", "openai-community/gpt2"]}
for name, models in GROUPS.items():
    d = f"{OUT}/{name}"; os.makedirs(d, exist_ok=True)
    body = "\n".join(f'sh("python scripts/gpu/evaluate.py {m} --limit {a.limit} --tasks {a.tasks} --out " + W + "/{m.split("/")[-1]}.eval.json")' for m in models)
    open(f"{d}/run.py", "w").write(f'''import os, subprocess
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "/kaggle/working"
{body}
print("BENCH_DONE")
''')
    json.dump({"id": f"{a.user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": a.gpu, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
               "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", list(GROUPS))
