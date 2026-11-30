"""Toy-scale topology / bus stages as Kaggle CPU kernels (they survive cloud-container restarts and run in parallel).
Each kernel copies the shared byte corpus (private dataset <user>/e2d-toy-data = this repo's data/), runs
scripts/run_experiment.py for ONE run name with a subset of methods (each kernel includes its own reference wirings),
and prints the final res.json as a line 'RESJSON <name> {...}' so results can be read back from the kernel log.
  python scripts/kaggle/make_cpu_kernels.py --user <kaggle-username> [--only e2d-s39a,...]
  cd scripts/kaggle/kernels && for k in e2d-s39a ...; do kaggle kernels push -p $k; done"""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--only", default="")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); a = p.parse_args()
K8 = "--K 8 --d 32 --h 1 --T 1500 --H 600"
STAGES = {  # kernel -> (run name, args, methods)
    "e2d-s39a": ("s39_bus_K8", K8, "topo_none,topo_all,bus@8,abus@8"),
    "e2d-s39b": ("s39_bus_K8", K8, "topo_ring,bus@32,bus@2,abus@32"),
    "e2d-s38a": ("s4_K8", K8, "topo_none,topo_all,topo_hypercube,topo_bistar,topo_inheavy"),
    "e2d-s38b": ("s4_K8", K8, "topo_ring,topo_outheavy,topo_ring@loop2,topo_cycle,topo_cycle@loop2"),
    # fresh run names: every comparison stays inside the Kaggle environment (local vs Kaggle drift ~0.01 bpb)
    "e2d-s38c": ("s38_K8", K8, "topo_none,topo_all,topo_hypercube,topo_bistar"),
    "e2d-s38d": ("s38_K8", K8, "topo_ring,topo_inheavy,topo_outheavy,topo_ring@loop2,topo_cycle,topo_cycle@loop2"),
    "e2d-s39c": ("s39_bus_K8", K8, "topo_circ2,abus@16,abus@64,bus@64,topo_hypercube"),
    "e2d-s40a": ("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "topo_none,topo_all,topo_ring"),
    "e2d-s40b": ("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "topo_cycle,topo_circ2"),
}
only = set(filter(None, a.only.split(",")))
for k, (name, args, meths) in STAGES.items():
    if only and k not in only: continue
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", k); os.makedirs(d, exist_ok=True)
    open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d")
os.chdir("/kaggle/tmp_e2d"); os.makedirs("data", exist_ok=True)
src = (glob.glob("/kaggle/input/**/train.bin", recursive=True) or [""])[0]; print("corpus", src, flush=True)
sh(f"cp {{os.path.dirname(src)}}/* data/")
sh("python scripts/run_experiment.py --name {name} {args} --methods {meths}")
r = json.load(open("results/{name}/res.json")); print("RESJSON {name}", json.dumps(r), flush=True)
sh("cp -r results /kaggle/working/"); print("CPU_STAGE_DONE")
''')
    json.dump({"id": f"{a.user}/{k}", "title": k, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
               "dataset_sources": [f"{a.user}/e2d-toy-data"], "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("wrote", k)
