"""e2d-confirm: a THIRD, untouched split (items 1000-1999; MMLU items 1000-1999 of the seed-0 shuffle) for HRM-Text-1B
(GPU0) and the LFM2.5 task-arithmetic merge lfm_ta05 (GPU1), to test the hidden-split 6/6 result whose BoolQ (+0.4) and
MMLU (+0.6) margins are within one standard error. ARC-C/WinoGrande have fewer than 2000 items: whatever remains past 1000."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--name", default="e2d-confirm")
p.add_argument("--branch", default="ccr-930d032e-oleun3")
a = p.parse_args(); B = "LiquidAI/LFM2.5-1.2B-Base"; W = "/kaggle/working"
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", a.name); os.makedirs(d, exist_ok=True)
T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob, torch
def sh(c, bg=False):
    print("+", c, flush=True)
    return subprocess.Popen(c, shell=True) if bg else subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "{W}"
P = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/x_reading/config.json", recursive=True)[0])); print("src", P, flush=True)
torch.save(dict(e2d_btx=True, members=[P + "/x_reading", P + "/x_knowledge", P + "/x_common"], ta_base="{B}", lam=0.5), W + "/lfm_ta05.pt")
E = lambda m, t, g: f"CUDA_VISIBLE_DEVICES={{g}} python scripts/gpu/evaluate.py {{m}} --offset 1000 --limit 1000 --mmlu_n 1000 --tasks {T} --out {{W}}/{{t}}.eval.json"
p0 = sh(E("sapientinc/HRM-Text-1B", "hrm_split3", 0), bg=True); p1 = sh(E(W + "/lfm_ta05.pt", "lfm_ta05_split3", 1), bg=True)
p0.wait(); p1.wait()
for f in sorted(os.listdir(W)):
    if f.endswith(".eval.json"): print("RESJSON", f, json.dumps(json.load(open(W + "/" + f))), flush=True)
print("CONFIRM_DONE")
''')
json.dump({"id": f"{a.user}/{a.name}", "title": a.name, "code_file": "run.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
           "competition_sources": [], "kernel_sources": [f"{a.user}/e2d-lfm"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
print("wrote", d)
