"""Harness for the E2D tiny-model session (Kaggle GPU). Builds the recipe's model, scores it on ten zero-shot tasks and
prints one line: RESULT score=<mean %> std=<standard error of the mean> time_s=<seconds>.
Tasks (500 items each, scripts/gpu/evaluate.py): ARC-C (acc_norm), ARC-E, WinoGrande, BoolQ, MMLU (500 random),
HellaSwag (acc_norm), and the held-out CommonsenseQA, Social IQa, QASC, PIQA (acc).
  python -m e2d.e2dtrue.run --out /kaggle/working"""
import argparse, json, math, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.e2dtrue import recipe as R

TASKS = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag,csqa,siqa,qasc,piqa"
KEYS = ["arc_challenge_acc_norm", "arc_easy_acc", "winogrande_acc", "boolq_acc", "mmlu_acc", "hellaswag_acc_norm",
        "csqa_acc", "siqa_acc", "qasc_acc", "piqa_acc"]
p = argparse.ArgumentParser(); p.add_argument("--out", default="/kaggle/working"); p.add_argument("--limit", type=int, default=500)
p.add_argument("--members", default="", help="testing: override the recipe's members (comma separated)")
a = p.parse_args(); t0 = time.time(); os.makedirs(a.out, exist_ok=True)
if a.members: R.MEMBERS = a.members.split(",")
import torch; DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sh(c):
    print("+", c, flush=True); return subprocess.run(c, shell=True).returncode


if len(R.MEMBERS) == 1 and not R.HEAL["steps"]:
    model = R.MEMBERS[0]   # a single member, scored as released
else:
    h = R.HEAL; ck = os.path.join(a.out, "merged")
    sh(f"python scripts/gpu/heal_hf.py --members {','.join(R.MEMBERS)} --kind {h['kind']} --r {h['r']} --steps {h['steps']} "
       f"--distill {h['distill']} --lr {h['lr']} --bs {h['bs']} --T {h['T']} --accum {h['accum']} --data {h['data']} "
       f"--hours {h['hours']} --device {DEV} {'--tie' if h.get('tie') else ''} --target {h.get('target', 'ensemble')} {'--distill_decay' if h.get('distill_decay') else ''} {('--layers ' + h['layers']) if h.get('layers') else ''} {'--fit_weights' if h.get('fit_weights') else ''} --out {ck} 2>&1 | grep --line-buffered -v -i warning")
    model = ck + ".pt"
    if h["steps"]:  # a healing crash leaves the init checkpoint: never score it as if it were healed
        import torch as _t; done = _t.load(model, map_location="cpu", weights_only=False).get("steps_done", 0)
        print(f"healing steps done: {done} / {h['steps']}", flush=True)
        if not done: print("HEAL_FAILED: no healing step finished", flush=True); sys.exit(1)
ev = os.path.join(a.out, "eval.json")
sh(f"python scripts/gpu/evaluate.py {model} --limit {a.limit} --mmlu_n {a.limit} --tasks {TASKS} --out {ev} 2>&1 | grep --line-buffered -v -i warning | tail -n 3")
d = json.load(open(ev)); acc = [d[k] for k in KEYS]
mu = 100 * sum(acc) / len(acc); se = 100 * math.sqrt(sum(x * (1 - x) / a.limit for x in acc)) / len(acc)
print("RESJSON", json.dumps({**d, "method": R.METHOD, "members": R.MEMBERS, "heal": R.HEAL}), flush=True)
print(f"RESULT score={mu:.4f} std={se:.4f} time_s={time.time() - t0:.0f}", flush=True)
