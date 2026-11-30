"""Generate the four Kaggle GPU notebooks of the GPT-2-small-scale E2D experiment.
  python scripts/kaggle/make_kernels.py --user <kaggle-username> [--tokens 1.2e9 --heal_tokens 4e8]
  then:  bash scripts/kaggle/kernels/push_all.sh      (needs `pip install kaggle` + ~/.kaggle/kaggle.json)
Order: e2d-experts-01 and e2d-experts-23 (run in parallel) -> e2d-heal and e2d-dense (parallel, read the experts).
Each notebook clones this repo, measures its throughput and fits the run into the 12 h session limit.
For the push to the HuggingFace Hub, add a Kaggle secret named HF_TOKEN (Add-ons > Secrets) to e2d-heal."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True)
p.add_argument("--tokens", type=float, default=1.2e9, help="tokens per expert")
p.add_argument("--heal_tokens", type=float, default=4e8); p.add_argument("--preset", default="gpt2s")
p.add_argument("--hours", type=float, default=10.5); p.add_argument("--hf_repo", default=None)
p.add_argument("--branch", default="ccr-930d032e-oleun3"); a = p.parse_args()
REPO = "https://github.com/KenyaWashed/seperated_models"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")

HEAD = f'''import os, subprocess, glob, shutil
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
sh("git clone -q --depth 1 -b {a.branch} {REPO} /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); sh("nvidia-smi -L")
W = "/kaggle/working"
'''
BODY = {
 "e2d-experts-01": f'sh("python scripts/gpu/train_worker.py --preset {a.preset} --ks 0,1 --tokens {a.tokens} --max_hours {a.hours} --out " + W + "/experts")',
 "e2d-experts-23": f'sh("python scripts/gpu/train_worker.py --preset {a.preset} --ks 2,3 --tokens {a.tokens} --max_hours {a.hours} --out " + W + "/experts")',
 "e2d-heal": f'''EX = "/kaggle/input/**/expert[0-9].pt"; sh("find /kaggle/input -name \"expert*.pt\"")
sh(f"torchrun --nproc_per_node $(nvidia-smi -L | wc -l) scripts/gpu/merge_heal.py --experts '{{EX}}' --mode cross --tokens {a.heal_tokens} --max_hours {a.hours - 1.5} --out " + W + "/merged")
B = "--limit 500 --tasks arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"  # same protocol as e2d-bench-*
sh("python scripts/gpu/evaluate.py " + W + "/merged/cross.pt " + B + " --out " + W + "/cross.bench.json")
sh("python scripts/gpu/evaluate.py " + W + "/merged/cross.pt --tasks wikitext,lambada --out " + W + "/cross.lm.json")
sh("python scripts/gpu/evaluate.py openai-community/gpt2 --tasks wikitext,lambada --out " + W + "/gpt2.lm.json")
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    if {a.hf_repo!r}: sh("python scripts/gpu/push_to_hub.py " + W + "/merged/cross.pt --repo {a.hf_repo}")
except Exception as e: print("HF push skipped:", e)''',
 "e2d-dense": f'''EX = "/kaggle/input/**/expert[0-9].pt"; sh("find /kaggle/input -name \"expert*.pt\"")
sh(f"torchrun --nproc_per_node $(nvidia-smi -L | wc -l) scripts/gpu/merge_heal.py --mode dense --preset {a.preset} --match_experts '{{EX}}' --heal_tokens {a.heal_tokens} --max_hours {a.hours - 1} --out " + W + "/dense")
sh("python scripts/gpu/evaluate.py " + W + "/dense/dense.pt")''',
}
TAIL = '''
for f in glob.glob(W + "/**/*.ckpt", recursive=True): os.remove(f)  # optimizer states: not needed in the output
print("DONE")
'''
SRC = {"e2d-heal": ["e2d-experts-01", "e2d-experts-23"], "e2d-dense": ["e2d-experts-01", "e2d-experts-23"]}
push = ["#!/bin/bash", "# push the notebooks; run heal/dense only after both expert notebooks have finished", "set -e", 'cd "$(dirname "$0")"']
for name, body in BODY.items():
    d = f"{OUT}/{name}"; os.makedirs(d, exist_ok=True)
    open(f"{d}/run.py", "w").write(HEAD + body + TAIL)
    json.dump({"id": f"{a.user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
               "competition_sources": [], "kernel_sources": [f"{a.user}/{s}" for s in SRC.get(name, [])], "model_sources": []},
              open(f"{d}/kernel-metadata.json", "w"), indent=1)
    push.append(f"{'# ' if name in SRC else ''}kaggle kernels push -p {name}")
push += ["# status:  kaggle kernels status <user>/<name>   outputs:  kaggle kernels output <user>/<name> -p out/"]
open(f"{OUT}/push_all.sh", "w").write("\n".join(push) + "\n"); os.chmod(f"{OUT}/push_all.sh", 0o755)
print("wrote", OUT)
