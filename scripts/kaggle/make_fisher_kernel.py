"""CPU kernel: Fisher-weighted merging (Matena & Raffel 2022; diag-FIM rules of arXiv 2612.09279) of the e2d-sft-q3
Qwen3-0.6B-Base experts, with the BASE as a member whose Fisher is measured on knowledge data (MMLU aux/val), so that
knowledge-critical weights stay near the base. Configs are evaluated on the VISIBLE split (offset 0); the winner is later
re-evaluated on the hidden split (--offset 500)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--src", default="e2d-sft-q3")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); p.add_argument("--n", type=int, default=64); p.add_argument("--name", default="e2d-q3f")
a = p.parse_args(); B = "Qwen/Qwen3-0.6B-Base"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob, torch
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "/kaggle/working"
P = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/x_reading/config.json", recursive=True)[0])); print("src", P, flush=True)
X = {{"reading": P + "/x_reading", "knowledge": P + "/x_knowledge", "common": P + "/x_common"}}
F = "python scripts/gpu/task_sft.py --device cpu --fisher {a.n}"
for g, path in X.items(): sh(f"{{F}} --base {{path}} --group {{g}} --out {{W}}/F_{{g}} 2>&1 | grep -v Warning | tail -n 2")
sh(f"{{F}} --base {B} --group mmlu --out {{W}}/F_base 2>&1 | grep -v Warning | tail -n 2")
FS = [f"{{W}}/F_{{g}}/fisher.pt" for g in X]; M = list(X.values())
JOBS = [("fisher_nobase", dict(fisher_wb=0.0)), ("fisher_base", dict(fisher_wb=1.0)), ("fisher_base_s2", dict(fisher_wb=1.0, fisher_s=2.0))]
for t, kw in JOBS:
    torch.save(dict(e2d_btx=True, members=M, ta_base="{B}", merge="fisher", fishers=FS, fisher_base=f"{{W}}/F_base/fisher.pt", **kw), f"{{W}}/{{t}}.pt")
    sh(f"python scripts/gpu/evaluate.py {{W}}/{{t}}.pt --limit 500 --mmlu_n 500 --tasks arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag --out {{W}}/{{t}}.eval.json")
    try: print("RESJSON", t, json.dumps(json.load(open(f"{{W}}/{{t}}.eval.json"))), flush=True)
    except Exception as ex: print("NORES", t, ex, flush=True)
    os.remove(f"{{W}}/{{t}}.pt")
for f in glob.glob(W + "/F_*/fisher.pt"): os.remove(f)
print("CPU_STAGE_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [f"{a.user}/{a.src}"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", a.name)
