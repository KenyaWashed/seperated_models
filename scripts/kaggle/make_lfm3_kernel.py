"""e2d-lfm3: no training. Reading-expert soup (LoRA reading experts with seeds 0, 1, 2 from e2d-lfm and e2d-lfm2) built
once in bf16 and saved (host RAM killed the in-merge 5-model soup), then task arithmetic with the knowledge and common
experts. Evaluated on the selection items (0-499) and the confirmation items (1000-1999)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-lfm3")
p.add_argument("--branch", default="ccr-930d032e-oleun3")
a = p.parse_args(); B = "LiquidAI/LFM2.5-1.2B-Base"; W = "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob, sys, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); sys.path.insert(0, "."); W = "{W}"
g = lambda n: os.path.dirname(glob.glob(f"/kaggle/input/**/{{n}}/config.json", recursive=True)[0])
R0, R1, R2, K, C = g("x_reading"), g("x_reading_s1"), g("x_reading_s2"), g("x_knowledge"), g("x_common"); print(R0, R1, R2, K, C, flush=True)
from e2d.hf_btx import build_btx
from transformers import AutoTokenizer
m = build_btx([R0, R1, R2], ta_base="{B}", lam=1 / 3, dtype=torch.bfloat16); m.half().save_pretrained(W + "/x_readsoup")
AutoTokenizer.from_pretrained(R0).save_pretrained(W + "/x_readsoup"); del m
RS = W + "/x_readsoup"
def ck(name, members, **kw): torch.save(dict(e2d_btx=True, members=members, ta_base="{B}", dtype="bf16", **kw), f"{{W}}/{{name}}.pt"); return f"{{W}}/{{name}}.pt"
E = lambda m, t, g_, ev: f"CUDA_VISIBLE_DEVICES={{g_}} python scripts/gpu/evaluate.py {{m}} {{ev}} --tasks {T} --out {{W}}/{{t}}.eval.json"
V, S3 = "--limit 500 --mmlu_n 500", "--offset 1000 --limit 1000 --mmlu_n 1000"
a_, b_ = ck("soup_ta05", [RS, K, C], lam=0.5), ck("soup_r1", [RS, K, C], lam=[1.0, 0.5, 0.5])
p0 = sh("; ".join([E(RS, "readsoup_vis", 0, V), E(a_, "soup_ta05_vis", 0, V), E(a_, "soup_ta05_s3", 0, S3)]), bg=True)
p1 = sh("; ".join([E(b_, "soup_r1_vis", 1, V), E(b_, "soup_r1_s3", 1, S3)]), bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir(W)):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open(W + "/" + f))), flush=True)
print("LFM3_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [f"{a.user}/e2d-lfm", f"{a.user}/e2d-lfm2"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
