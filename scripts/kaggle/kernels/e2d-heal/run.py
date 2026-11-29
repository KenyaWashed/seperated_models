import os, subprocess, glob, shutil
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
sh("git clone -q --depth 1 -b ccr-930d032e-oleun3 https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); sh("nvidia-smi -L")
W = "/kaggle/working"
EX = "/kaggle/input/*/experts/expert*.pt"
sh(f"torchrun --nproc_per_node $(nvidia-smi -L | wc -l) scripts/gpu/merge_heal.py --experts '{EX}' --mode cross --tokens 400000000.0 --max_hours 9.0 --out " + W + "/merged")
sh("python scripts/gpu/evaluate.py " + W + "/merged/cross.pt")
sh("python scripts/gpu/evaluate.py openai-community/gpt2 --out " + W + "/gpt2.eval.json")
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    if 'YOUR_HF_USERNAME/e2d-gpt2s': sh("python scripts/gpu/push_to_hub.py " + W + "/merged/cross.pt --repo YOUR_HF_USERNAME/e2d-gpt2s")
except Exception as e: print("HF push skipped:", e)
for f in glob.glob(W + "/**/*.ckpt", recursive=True): os.remove(f)  # optimizer states: not needed in the output
print("DONE")
