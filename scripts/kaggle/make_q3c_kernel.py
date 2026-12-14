"""e2d-sft-q3c (2 x T4): the two levers for the hidden-split gaps (BoolQ -10.6, MMLU -6.8 vs HRM-Text-1B).
GPU0  (Twin-Merging variant: the shared model is keep_mlp, deltas are theta_e - keep_mlp)
  1. routed r=128 with --shared_ta "lam=0.5,keep=[.]mlp[.]", eval VISIBLE and HIDDEN.
  2. A Qwen3-0.6B reading expert with early stopping (seed 0) for the 2-seed reading soup, eval visible.
(Qwen3.5-0.8B-Base was dropped: weaker than Qwen3-0.6B on MMLU and BoolQ.)
GPU1  (interference lever: routed task vectors, e2d/routed.py; experts of e2d-sft-q3 via kernel_sources)
  3. routed r=256 and r=128 (Qwen3-0.6B-Base shared, R/K/C deltas, router on train splits), eval VISIBLE and HIDDEN.
  4. A second Qwen3-0.6B reading expert (seed 1, early stopping) for a 2-seed reading soup, eval visible.
Configs are chosen on VISIBLE (items 0-499); only the chosen one counts on HIDDEN (500-999)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-sft-q3c")
p.add_argument("--src", default="e2d-sft-q3"); p.add_argument("--branch", default="ccr-930d032e-oleun3")
p.add_argument("--rsteps", type=int, default=3000); p.add_argument("--limit", type=int, default=500)
p.add_argument("--assign", default="boolq:R,arc:K,obqa:K,sciq:K,winogrande:C,hellaswag:none,mmlu_aux:none",
               help="task -> expert key (R/K/C) or none; set it from each expert's standalone VISIBLE scores")
a = p.parse_args(); B, W = "Qwen/Qwen3-0.6B-Base", "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
P = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/x_reading/config.json", recursive=True)[0])); print("src", P, flush=True)
R, K, C = P + "/x_reading", P + "/x_knowledge", P + "/x_common"; W = "{W}"
def E(m, t, g, off=0): return f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/evaluate.py {{m}} --limit {a.limit} --mmlu_n {a.limit} --offset {{off}} --tasks {T} --out {{W}}/{{t}}{{'_hid' if off else ''}}.eval.json"
S = "python scripts/gpu/task_sft.py"
BR = "python scripts/gpu/build_routed.py --shared {B} --experts R=" + R + ",K=" + K + ",C=" + C + " --assign {a.assign} --n_per 300 --device cuda"
g0 = [f"CUDA_VISIBLE_DEVICES=0 {{BR}} --rank 128 --shared_ta 'lam=0.5,keep=[.]mlp[.]' --out {{W}}/routed_km_r128.pt > {{W}}/routed_km_r128.log 2>&1", f"tail -n 3 {{W}}/routed_km_r128.log",
      E(f"{{W}}/routed_km_r128.pt", "routed_km_r128", 0), E(f"{{W}}/routed_km_r128.pt", "routed_km_r128", 0, 500),
      f"CUDA_VISIBLE_DEVICES=0 {{S}} --base {B} --group reading --steps {a.rsteps} --seed 0 --holdout 500 --eval_every 250 --hours 3 --out {{W}}/x_reading_s0 > {{W}}/x_reading_s0.log 2>&1",
      "tail -n 4 " + W + "/x_reading_s0.log", E(W + "/x_reading_s0", "x_reading_s0", 0)]
p0 = sh("; ".join(g0), bg=True)
g1 = []
for r in (256, 128):
    g1 += [f"CUDA_VISIBLE_DEVICES=1 {{BR}} --rank {{r}} --out {{W}}/routed_r{{r}}.pt > {{W}}/routed_r{{r}}.log 2>&1", f"tail -n 3 {{W}}/routed_r{{r}}.log",
           E(f"{{W}}/routed_r{{r}}.pt", f"routed_r{{r}}", 1), E(f"{{W}}/routed_r{{r}}.pt", f"routed_r{{r}}", 1, 500)]
g1 += [f"CUDA_VISIBLE_DEVICES=1 {{S}} --base {B} --group reading --steps {a.rsteps} --seed 1 --holdout 500 --eval_every 250 --hours 3 --out {{W}}/x_reading_s1 > {{W}}/x_reading_s1.log 2>&1",
       "tail -n 4 " + W + "/x_reading_s1.log", E(W + "/x_reading_s1", "x_reading_s1", 1)]
p1 = sh("; ".join(g1), bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir(W)):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open(W + "/" + f))), flush=True)
print("SFT_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [f"{a.user}/{a.src}"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
