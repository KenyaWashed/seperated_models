"""e2d-sft-q3b: toward beating HRM-Text-1B on ALL six tasks with < 1.18B params, reusing the Qwen3-0.6B-Base experts
of e2d-sft-q3 (kernel_sources). GPU0: a longer BoolQ expert (reading2). GPU1: task-arithmetic merges of the old experts
(lam grid), then an MMLU expert (mmlu_aux + MMLU val/dev). Then: evals of the new experts, 4-expert merges and a 3-expert
BTX (reading2, knowledge, common; 1.12B)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-sft-q3b")
p.add_argument("--src", default="e2d-sft-q3"); p.add_argument("--branch", default="ccr-930d032e-oleun3")
p.add_argument("--rsteps", type=int, default=3000); p.add_argument("--msteps", type=int, default=3000); p.add_argument("--limit", type=int, default=500)
a = p.parse_args(); B = "Qwen/Qwen3-0.6B-Base"; W = "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
P = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/x_reading/config.json", recursive=True)[0])); print("src", P, flush=True)
R, K, C = P + "/x_reading", P + "/x_knowledge", P + "/x_common"; W = "{W}"
E = lambda m, t, g: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/evaluate.py {{m}} --limit {a.limit} --mmlu_n {a.limit} --tasks {T} --out {{W}}/{{t}}.eval.json"
def ck(name, members, **kw): torch.save(dict(e2d_btx=True, members=members, **kw), f"{{W}}/{{name}}.pt"); return f"{{W}}/{{name}}.pt"
S = "python scripts/gpu/task_sft.py --base {B}"
p0 = sh(f"CUDA_VISIBLE_DEVICES=0 {{S}} --group reading --steps {a.rsteps} --hours 4 --out {{W}}/x_reading2 > {{W}}/x_reading2.log 2>&1", bg=True)
tas = [ck("km_gpu", [R, K, C], ta_base="{B}", lam=0.5, ta_keep="[.]mlp[.]")]  # CPU result 47.8/77.2/63.4/78.6/55.0/53.0: GPU consistency check
cmd = "; ".join(E(m, os.path.basename(m)[:-3], 1) for m in tas)
p1 = sh(cmd + f"; CUDA_VISIBLE_DEVICES=1 {{S}} --group mmlu --steps {a.msteps} --lr 5e-6 --hours 4 --out {{W}}/x_mmlu > {{W}}/x_mmlu.log 2>&1", bg=True)
p0.wait(); p1.wait(); sh(f"tail -n 3 {{W}}/x_reading2.log {{W}}/x_mmlu.log")
R2, M = W + "/x_reading2", W + "/x_mmlu"
p0 = sh(f"CUDA_VISIBLE_DEVICES=0 python scripts/gpu/task_sft.py --btx {{R2}},{{K}},{{C}} --group all --top_k 2 --steps 400 --out {{W}}/btx2 > {{W}}/btx2.log 2>&1; tail -n 3 {{W}}/btx2.log; " + E(W + "/btx2.pt", "btx2", 0), bg=True)
ms = [ck("km_r2", [R2, K, C], ta_base="{B}", lam=0.5, ta_keep="[.]mlp[.]"), ck("km_r2_mlpread", [R2, K, C], ta_base="{B}", lam=0.5, lam_mlp=[0.5, 0, 0]),
      ck("km4_mmlumlp", [R2, K, C, M], ta_base="{B}", lam=0.5, lam_mlp=[0, 0, 0, 0.5]), ck("ta4_05", [R2, K, C, M], ta_base="{B}", lam=0.5)]
p1 = sh("; ".join([E(R2, "x_reading2", 1), E(M, "x_mmlu", 1)] + [E(m, os.path.basename(m)[:-3], 1) for m in ms]), bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir(W)):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open(W + "/" + f))), flush=True)
print("SFT_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [f"{a.user}/{a.src}"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
