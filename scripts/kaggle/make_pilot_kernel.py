"""CPU pilot gate (user policy, Dec 14): a new method is first trained briefly on CPU next to the current method at the
SAME small budget and scored on the task it targets; it goes to GPU only if it beats the current method (or has a
>= 0.7 chance of doing so at full budget). Arms are task_sft.py argument strings; each arm is scored on --tasks.
  python scripts/kaggle/make_pilot_kernel.py --user U --name e2d-pilot-boolq --tasks boolq --limit 300 \
     --arm "lora:--lora 64" --arm "fullft:--optim adafactor --lr 1e-5"
"""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", required=True)
p.add_argument("--base", default="LiquidAI/LFM2.5-1.2B-Base"); p.add_argument("--group", default="reading")
p.add_argument("--steps", type=int, default=200); p.add_argument("--bs", type=int, default=4)
p.add_argument("--tasks", default="boolq"); p.add_argument("--limit", type=int, default=300)
p.add_argument("--arm", action="append", required=True, help="name:task_sft args"); p.add_argument("--branch", default="ccr-930d032e-oleun3")
a = p.parse_args(); W = "/kaggle/working"
arms = [x.split(":", 1) for x in a.arm]
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, time
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' peft || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "{W}"
for name, args in {arms!r}:
    t = time.time()
    sh(f"python scripts/gpu/task_sft.py --base {a.base} --group {a.group} --steps {a.steps} --bs {a.bs} --device cpu --hours 4 {{args}} --out {{W}}/{{name}} 2>&1 | grep -v -i warning | tail -n 4")
    print("TRAIN_SEC", name, int(time.time() - t), flush=True)
    sh(f"python scripts/gpu/evaluate.py {{W}}/{{name}} --limit {a.limit} --tasks {a.tasks} --out {{W}}/{{name}}.eval.json")
    try: print("RESJSON", name, json.dumps(json.load(open(f"{{W}}/{{name}}.eval.json"))), flush=True)
    except Exception as ex: print("NORES", name, ex, flush=True)
    sh(f"rm -rf {{W}}/{{name}}")
print("PILOT_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
