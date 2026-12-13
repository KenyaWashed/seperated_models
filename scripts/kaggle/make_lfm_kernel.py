"""e2d-lfm: LFM2.5-1.2B-Base (1.17B < 1.18B) already leads HRM-Text-1B on 5/6 visible tasks (49.2/77.4/57.6/72.8/56.8/52.6);
BoolQ (72.8 vs 86.2) is the gap. LoRA task experts (rank 64, merged into full weights) fit a T4. GPU0: reading expert
(BoolQ) then knowledge; GPU1: commonsense expert. Merges: reading alone into the base at lam 0.5/1.0, keep-FFN
(base feed_forward kept), ta0.5 of three. Protocol R, visible split."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-lfm")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); p.add_argument("--steps", type=int, default=1500); p.add_argument("--limit", type=int, default=500)
p.add_argument("--lora", type=int, default=64)
a = p.parse_args(); B = "LiquidAI/LFM2.5-1.2B-Base"; W = "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' peft || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "{W}"
E = lambda m, t, g: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/evaluate.py {{m}} --limit {a.limit} --mmlu_n {a.limit} --tasks {T} --out {{W}}/{{t}}.eval.json"
S = lambda g, grp: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/task_sft.py --base {B} --group {{grp}} --steps {a.steps} --lora {a.lora} --hours 3 --out {{W}}/x_{{grp}} > {{W}}/x_{{grp}}.log 2>&1; tail -n 4 {{W}}/x_{{grp}}.log"
def ck(name, members, **kw): torch.save(dict(e2d_btx=True, members=members, ta_base="{B}", **kw), f"{{W}}/{{name}}.pt"); return f"{{W}}/{{name}}.pt"
p0 = sh(S(0, "reading") + "; " + E(W + "/x_reading", "lfm_x_reading", 0) + "; " + S(0, "knowledge"), bg=True)
p1 = sh(S(1, "common"), bg=True)
p0.wait(); p1.wait()
R, K, C = W + "/x_reading", W + "/x_knowledge", W + "/x_common"
ms = [ck("lfm_read05", [R], lam=0.5), ck("lfm_read10_keepff", [R], lam=1.0, ta_keep="feed_forward"),
      ck("lfm_ta05", [R, K, C], lam=0.5), ck("lfm_keepff", [R, K, C], lam=0.5, ta_keep="feed_forward"),
      ck("lfm_r1_rest05", [R, K, C], lam=[1.0, 0.5, 0.5])]
p0 = sh("; ".join(E(m, os.path.basename(m)[:-3], 0) for m in ms[:3]), bg=True)
p1 = sh("; ".join(E(m, os.path.basename(m)[:-3], 1) for m in ms[3:]), bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir(W)):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open(W + "/" + f))), flush=True)
print("LFM_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
