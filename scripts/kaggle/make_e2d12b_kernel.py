"""Kaggle CPU kernels for the E2D-1.2B autoresearch session (no GPU; GPU ideas go to .auto/gpu_queue.md).
  experts : python scripts/kaggle/make_e2d12b_kernel.py experts            -> e2d12b-x-{reading,knowledge,common}
  measure : python scripts/kaggle/make_e2d12b_kernel.py measure --hash H [--mode base]
The measure kernel embeds the CURRENT e2d/e2d12b/*.py (so an uncommitted candidate is measured exactly as written) and
reads the three expert adapters through kernel_sources. Username comes from ~/.kaggle/kaggle.json (never committed)."""
import argparse, base64, glob, json, os
p = argparse.ArgumentParser(); p.add_argument("mode", choices=["experts", "measure"]); p.add_argument("--hash", default="")
p.add_argument("--kind", default="pipeline", choices=["pipeline", "base"]); p.add_argument("--steps", type=int, default=150)
p.add_argument("--branch", default="autoresearch/e2d-1.2b"); p.add_argument("--base", default="LiquidAI/LFM2-1.2B")
a = p.parse_args()
U = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KD = os.path.join(R, ".auto", "kernels"); GROUPS = ["reading", "knowledge", "common"]


def write(slug, code, sources):
    d = os.path.join(KD, slug); os.makedirs(d, exist_ok=True); open(f"{d}/run.py", "w").write(code)
    json.dump({"id": f"{U}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
               "competition_sources": [], "kernel_sources": [f"{U}/{s}" for s in sources], "model_sources": []},
              open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print(d)


HEAD = '''import os, subprocess, json, glob, base64, sys
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' peft || true")
'''
if a.mode == "experts":
    for g in GROUPS:
        write(f"e2d12b-x-{g}", HEAD + f'''sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
sh("python scripts/gpu/task_sft.py --base {a.base} --group {g} --steps {a.steps} --bs 4 --device cpu --lora 16 --save_adapter --hours 8 --out /kaggle/working/adapter_{g} 2>&1 | grep -v -i warning | tail -n 6")
print("EXPERT_DONE", "{g}", os.path.exists("/kaggle/working/adapter_{g}/adapter_config.json"))
''', [])
else:
    files = {os.path.relpath(f, R): base64.b64encode(open(f, "rb").read()).decode() for f in sorted(glob.glob(os.path.join(R, "e2d/e2d12b/*.py")))}
    slug = f"e2d12b-m-{a.hash}"
    code = HEAD + f'''FILES = {files!r}
os.makedirs("/kaggle/tmp/e2d/e2d12b", exist_ok=True); open("/kaggle/tmp/e2d/__init__.py", "w").close()
for rel, b in FILES.items(): open("/kaggle/tmp/" + rel, "wb").write(base64.b64decode(b))
os.chdir("/kaggle/tmp")
ad = []
for g in {GROUPS!r}:
    hits = glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True); ad.append(os.path.dirname(hits[0]) if hits else None)
print("adapters", ad, flush=True)
arg = "" if "{a.kind}" == "base" else "--adapters " + ",".join(ad)
sh(f"python -m e2d.e2d12b.light_eval --base {a.base} {{arg}} --out /kaggle/working/result.json 2>&1 | grep -v -i warning | tail -n 5")
print("MEASURE_DONE", flush=True)
'''
    write(slug, code, [] if a.kind == "base" else [f"e2d12b-x-{g}" for g in GROUPS])
