import os, subprocess, glob, shutil
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=True)
sh("git clone -q --depth 1 -b ccr-930d032e-oleun3 https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); sh("nvidia-smi -L")
W = "/kaggle/working"
sh("python scripts/gpu/train_worker.py --preset gpt2s --ks 2,3 --tokens 1200000000.0 --max_hours 10.5 --out " + W + "/experts")
for f in glob.glob(W + "/**/*.ckpt", recursive=True): os.remove(f)  # optimizer states: not needed in the output
print("DONE")
