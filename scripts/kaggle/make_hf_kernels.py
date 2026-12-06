"""Kaggle GPU kernel: E2D merge of two pretrained models (e.g. Qwen2.5-0.5B + Qwen2.5-0.5B-Instruct, ~1B total, matched
to HRM-Text-1B), heal connectors on the 2 T4s in parallel (GPU0: cross, GPU1: diag control), then score
ensemble / cross / diag / members with scripts/gpu/evaluate.py (the same protocol as e2d-bench-*).
  python scripts/kaggle/make_hf_kernels.py --user <kaggle-username> && cd scripts/kaggle/kernels && kaggle kernels push -p e2d-hfmerge"""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-hfmerge")
p.add_argument("--members", default="Qwen/Qwen2.5-0.5B,Qwen/Qwen2.5-0.5B-Instruct"); p.add_argument("--r", type=int, default=64)
p.add_argument("--steps", type=int, default=1500); p.add_argument("--hours", type=float, default=6.0)
p.add_argument("--limit", type=int, default=500); p.add_argument("--branch", default="ccr-930d032e-oleun3")
p.add_argument("--mix", type=float, default=0.0); p.add_argument("--data", default="HuggingFaceFW/fineweb-edu:sample-10BT")
p.add_argument("--smoke", action="store_true", help="CPU kernel, tiny run (pipeline check)")
p.add_argument("--distill", type=float, default=0.0); p.add_argument("--kind2", default="diag"); p.add_argument("--r2", type=int, default=0); p.add_argument("--tasks", default="arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"); a = p.parse_args()
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
H = f"python scripts/gpu/heal_hf.py --members {a.members} --r {a.r} --bs 1 --T 1024 --accum 8 --mix {a.mix} --data {a.data} --distill {a.distill}"
if a.smoke: H = f"python scripts/gpu/heal_hf.py --members {a.members} --r 8 --bs 1 --T 128 --accum 1 --device cpu --val_tokens 4096"; a.steps, a.limit = 20, 16
E = f"python scripts/gpu/evaluate.py {{m}} --limit {a.limit} --tasks {a.tasks} --out /kaggle/working/{{t}}.eval.json"
o2 = a.kind2 if not a.r2 else f"{a.kind2}{a.r2}"  # second GPU: the diag control, or a second promising variant (e.g. cross, r=128)
evals = [("/kaggle/working/ens.pt", "ens"), ("/kaggle/working/cross.pt", "cross"), (f"/kaggle/working/{o2}.pt", o2)] + \
        [(m, m.split("/")[-1]) for m in a.members.split(",")]
open(f"{d}/run.py", "w").write(f'''import os, subprocess
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=True)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
sh("{H} --steps 0 --out /kaggle/working/ens")
p0 = sh("CUDA_VISIBLE_DEVICES=0 {H} --kind cross --steps {a.steps} --hours {a.hours} --out /kaggle/working/cross > /kaggle/working/cross.log 2>&1", bg=True)
import time; time.sleep(240)  # stagger: let process 0 finish its CPU-side merge first
p1 = sh("CUDA_VISIBLE_DEVICES=1 {H.replace(f'--r {a.r} ', f'--r {a.r2 or a.r} ')} --kind {a.kind2} --steps {a.steps} --hours {a.hours} --out /kaggle/working/{o2} > /kaggle/working/{o2}.log 2>&1", bg=True)
p0.wait(); p1.wait(); sh("grep -h 'step\\\\|RESULT\\\\|val loss\\\\|connector' /kaggle/working/cross.log /kaggle/working/{o2}.log || true; tail -n 25 /kaggle/working/cross.log /kaggle/working/{o2}.log")
''' + "\n".join(f'sh("{E.format(m=m, t=t)}")' for m, t in evals) + '\nprint("HFMERGE_DONE")\n')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": not a.smoke, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
