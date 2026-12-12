"""e2d-q35: the Qwen3-0.6B base caps BoolQ (~84) and MMLU (~52-55); try a stronger base under 1.18B:
Qwen3.5-0.8B-Base (Qwen3_5ForCausalLM text model, 752M, hybrid linear/full attention). GPU0: knowledge then reading
expert; GPU1: base eval then commonsense expert. Then evals of the reading expert and of the merges (ta0.5, ta0.4,
keep_mlp). Protocol R on the visible split (items 0-499, MMLU random 500)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-q35")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); p.add_argument("--steps", type=int, default=1500); p.add_argument("--limit", type=int, default=500)
a = p.parse_args(); B = "Qwen/Qwen3.5-0.8B-Base"; W = "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true"); sh("pip install -q flash-linear-attention || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "{W}"
E = lambda m, t, g: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/evaluate.py {{m}} --limit {a.limit} --mmlu_n {a.limit} --tasks {T} --out {{W}}/{{t}}.eval.json"
S = lambda g, grp: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/task_sft.py --base {B} --group {{grp}} --steps {a.steps} --hours 3.5 --out {{W}}/x_{{grp}} > {{W}}/x_{{grp}}.log 2>&1; tail -n 3 {{W}}/x_{{grp}}.log"
def ck(name, members, **kw): torch.save(dict(e2d_btx=True, members=members, ta_base="{B}", **kw), f"{{W}}/{{name}}.pt"); return f"{{W}}/{{name}}.pt"
p0 = sh(S(0, "knowledge") + "; " + S(0, "reading"), bg=True)
p1 = sh(E("{B}", "q35base", 1) + "; " + S(1, "common"), bg=True)
p0.wait(); p1.wait()
X = [W + "/x_reading", W + "/x_knowledge", W + "/x_common"]
ms = [ck("q35_ta05", X, lam=0.5), ck("q35_km", X, lam=0.5, ta_keep="[.]mlp[.]"), ck("q35_ta04", X, lam=0.4)]
p0 = sh("; ".join([E(ms[0], "q35_ta05", 0), E(ms[2], "q35_ta04", 0)]), bg=True)
p1 = sh("; ".join([E(ms[1], "q35_km", 1), E(X[0], "q35_x_reading", 1)]), bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir(W)):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open(W + "/" + f))), flush=True)
print("Q35_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
