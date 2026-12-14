"""CPU pilot: layer-wise learned task arithmetic (scripts/gpu/ada_merge.py) on the e2d-lfm LoRA experts of
LFM2.5-1.2B-Base, then the six-task eval on the VISIBLE split (items 0-499, MMLU random 500). Compare with lfm_ta05
(67.2 / 87.6 / 67.0 / 82.6 / 58.2 / 58.8). If it wins on visible, the hidden (500-999) and split-3 (1000-1999) evals follow."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-ada")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); p.add_argument("--steps", type=int, default=60); p.add_argument("--hours", type=float, default=3.5)
p.add_argument("--reading", default="x_reading"); p.add_argument("--extra", default="", help="extra ada_merge args"); p.add_argument("--src", default="e2d-lfm")
a = p.parse_args(); B = "LiquidAI/LFM2.5-1.2B-Base"; W = "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "{W}"
g = lambda n: os.path.dirname(glob.glob(f"/kaggle/input/**/{{n}}/config.json", recursive=True)[0])
X = ",".join([g("{a.reading}"), g("x_knowledge"), g("x_common")]); print(X, flush=True)
sh(f"python scripts/gpu/ada_merge.py --base {B} --experts {{X}} --steps {a.steps} --hours {a.hours} {a.extra} --out {{W}}/ada 2>&1 | grep -v -i warning")
sh(f"python scripts/gpu/evaluate.py {{W}}/ada --limit 500 --mmlu_n 500 --tasks arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag --out {{W}}/ada_vis.eval.json")
try: print("RESJSON ada_vis", json.dumps(json.load(open(W + "/ada_vis.eval.json"))), flush=True)
except Exception as ex: print("NORES", ex, flush=True)
try: print("LAM", json.dumps(json.load(open(W + "/ada/ada_lam.json"))["lam"]), flush=True)
except Exception as ex: print("NOLAM", ex, flush=True)
print("ADA_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [f"{a.user}/e2d-lfm"] + ([f"{a.user}/{a.src}"] if a.src != "e2d-lfm" else []), "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
