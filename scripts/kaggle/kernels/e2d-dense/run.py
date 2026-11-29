import os, subprocess, glob, shutil
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
sh("git clone -q --depth 1 -b ccr-930d032e-oleun3 https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); sh("nvidia-smi -L")
W = "/kaggle/working"
EX = "/kaggle/input/*/experts/expert*.pt"
sh(f"torchrun --nproc_per_node $(nvidia-smi -L | wc -l) scripts/gpu/merge_heal.py --mode dense --preset gpt2s --match_experts '{EX}' --heal_tokens 400000000.0 --max_hours 9.5 --out " + W + "/dense")
sh("python scripts/gpu/evaluate.py " + W + "/dense/dense.pt")
for f in glob.glob(W + "/**/*.ckpt", recursive=True): os.remove(f)  # optimizer states: not needed in the output
print("DONE")
