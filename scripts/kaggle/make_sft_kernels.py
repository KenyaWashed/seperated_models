"""Kaggle GPU kernel (2x T4): task-specialised experts from ONE base, composed with BTX, scored on HRM-Text's suite.
GPU0: reading expert, then commonsense expert. GPU1: knowledge expert. Then GPU0 trains the BTX routers while GPU1
scores the experts; finally both score the compositions (BTX top-2, zero-router mean of all MLPs, full weight soup).
  python scripts/kaggle/make_sft_kernels.py --user <kaggle-username> && cd scripts/kaggle/kernels && kaggle kernels push -p e2d-sft"""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-sft")
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B"); p.add_argument("--steps", type=int, default=1500); p.add_argument("--hours", type=float, default=2.2)
p.add_argument("--router_steps", type=int, default=400); p.add_argument("--limit", type=int, default=500)
p.add_argument("--branch", default="ccr-930d032e-oleun3"); p.add_argument("--tasks", default="arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag")
p.add_argument("--mtl", action="store_true", help="CONTROL kernel: ONE model fine-tuned on ALL groups. GPU0: 3x steps (equal total\
 compute to the 3 experts), GPU1: 1x steps (equal per-worker steps); both scored like the experts")
p.add_argument("--sfx", default="", help="'_x': held-out training groups (no evaluated benchmark in training)")
a = p.parse_args()
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
W = "/kaggle/working"; S = f"python scripts/gpu/task_sft.py --base {a.base} --steps {a.steps} --hours {a.hours}"
E = f"python scripts/gpu/evaluate.py {{m}} --limit {a.limit} --tasks {a.tasks} --out {W}/{{t}}.eval.json"
X = [f"{W}/x_reading", f"{W}/x_knowledge", f"{W}/x_common"]
HEAD = f'''import os, subprocess, json, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
'''
if a.mtl:
    S3 = f"python scripts/gpu/task_sft.py --base {a.base} --steps {3 * a.steps} --hours {3 * a.hours}"
    open(f"{d}/run.py", "w").write(HEAD + f'''
p0 = sh("CUDA_VISIBLE_DEVICES=0 {S3} --group all{a.sfx} --out {W}/x_all3 > {W}/x_all3.log 2>&1; tail -n 3 {W}/x_all3.log; CUDA_VISIBLE_DEVICES=0 {E.format(m=W + '/x_all3', t='x_all3')}", bg=True)
p1 = sh("CUDA_VISIBLE_DEVICES=1 {S} --group all{a.sfx} --out {W}/x_all1 > {W}/x_all1.log 2>&1; tail -n 3 {W}/x_all1.log; CUDA_VISIBLE_DEVICES=1 {E.format(m=W + '/x_all1', t='x_all1')}", bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir("{W}")):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open("{W}/" + f))), flush=True)
print("SFT_DONE")
''')
else: open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
p0 = sh("CUDA_VISIBLE_DEVICES=0 {S} --group reading{a.sfx} --out {X[0]} > {W}/x_reading.log 2>&1 && CUDA_VISIBLE_DEVICES=0 {S} --group common{a.sfx} --out {X[2]} > {W}/x_common.log 2>&1", bg=True)
p1 = sh("CUDA_VISIBLE_DEVICES=1 {S} --group knowledge{a.sfx} --out {X[1]} > {W}/x_knowledge.log 2>&1", bg=True)
p0.wait(); p1.wait(); sh("tail -n 4 {W}/x_*.log")
M = "{",".join(X)}"
torch.save({{"e2d_btx": True, "members": M.split(","), "top_k": 3}}, "{W}/btx_mean.pt")
torch.save({{"e2d_btx": True, "members": M.split(","), "soup": True}}, "{W}/soup.pt")
p0 = sh(f"CUDA_VISIBLE_DEVICES=0 python scripts/gpu/task_sft.py --btx {{M}} --group all{a.sfx} --top_k 2 --steps {a.router_steps} --out {W}/btx > {W}/btx.log 2>&1; tail -n 3 {W}/btx.log; CUDA_VISIBLE_DEVICES=0 {E.format(m=W + '/btx.pt', t='btx')}", bg=True)
p1 = sh("; ".join("CUDA_VISIBLE_DEVICES=1 " + c for c in ["{E.format(m=X[0], t='x_reading')}", "{E.format(m=X[1], t='x_knowledge')}", "{E.format(m=X[2], t='x_common')}", "{E.format(m=a.base, t='base')}"]), bg=True)
p0.wait(); p1.wait()
p0 = sh("CUDA_VISIBLE_DEVICES=0 {E.format(m=W + '/btx_mean.pt', t='btx_mean')}", bg=True)
p1 = sh("CUDA_VISIBLE_DEVICES=1 {E.format(m=W + '/soup.pt', t='soup')}", bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir("{W}")):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open("{W}/" + f))), flush=True)
print("SFT_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
