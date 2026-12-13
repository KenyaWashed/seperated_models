"""e2d-lfm2: BoolQ is the last gap (LFM ta0.5 visible 67.2/87.6/67.0/82.6/58.2/58.8; the reading LoRA alone 83.8).
Same-task soups usually beat single fine-tunes (model soups), so: two more reading LoRA experts with seeds 1 and 2
(GPU0, GPU1), a reading soup of the three, and merges with it. Reuses e2d-lfm's experts (kernel_sources)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-lfm2")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); p.add_argument("--steps", type=int, default=1500); p.add_argument("--limit", type=int, default=500)
a = p.parse_args(); B = "LiquidAI/LFM2.5-1.2B-Base"; W = "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' peft || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "{W}"
P = os.path.dirname(glob.glob("/kaggle/input/**/x_reading/config.json", recursive=True)[0]); P = os.path.dirname(P); print("src", P, flush=True)
R0, K, C = P + "/x_reading", P + "/x_knowledge", P + "/x_common"
E = lambda m, t, g: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/evaluate.py {{m}} --limit {a.limit} --mmlu_n {a.limit} --tasks {T} --out {{W}}/{{t}}.eval.json"
S = lambda g, sd: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/task_sft.py --base {B} --group reading --seed {{sd}} --steps {a.steps} --lora 64 --hours 3.5 --out {{W}}/x_reading_s{{sd}} > {{W}}/r{{sd}}.log 2>&1; tail -n 3 {{W}}/r{{sd}}.log"
def ck(name, members, **kw): torch.save(dict(e2d_btx=True, members=members, ta_base="{B}", **kw), f"{{W}}/{{name}}.pt"); return f"{{W}}/{{name}}.pt"
p0 = sh(S(0, 1), bg=True); p1 = sh(S(1, 2), bg=True); p0.wait(); p1.wait()
R = [R0, W + "/x_reading_s1", W + "/x_reading_s2"]
ms = [ck("lfm_readsoup", R, lam=1 / 3), ck("lfm_readsoup_ta05", R + [K, C], lam=[1 / 6, 1 / 6, 1 / 6, 0.5, 0.5]),
      ck("lfm_readsoup1_ta05", R + [K, C], lam=[1 / 3, 1 / 3, 1 / 3, 0.5, 0.5]), ck("lfm_s1_ta05", [R[1], K, C], lam=0.5)]
p0 = sh("; ".join([E(ms[0], "lfm_readsoup", 0), E(ms[2], "lfm_readsoup1_ta05", 0)]), bg=True)
p1 = sh("; ".join([E(ms[1], "lfm_readsoup_ta05", 1), E(R[1], "lfm_x_reading_s1", 1), E(ms[3], "lfm_s1_ta05", 1)]), bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir(W)):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open(W + "/" + f))), flush=True)
print("LFM2_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [f"{a.user}/e2d-lfm"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
