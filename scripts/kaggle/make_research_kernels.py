"""Build Kaggle CPU and GPU kernels for E2D scaling research on branch `new_approach`.

CPU-only modes (0 GPU hours):
  python scripts/kaggle/make_research_kernels.py cpu_cand --cand 11_wudi.py --slug e2d-cpu-wudi
  python scripts/kaggle/make_research_kernels.py cpu_base --tier small --slug e2d-cpu-base-small
  python scripts/kaggle/make_research_kernels.py cpu_base --tier mid --slug e2d-cpu-base-mid

GPU modes (DO NOT push without checking quota and reset time):
  python scripts/kaggle/make_research_kernels.py gpu_ord1 --slug e2d-gpu-ord1
  python scripts/kaggle/make_research_kernels.py gpu_ord2 --slug e2d-gpu-ord2
  python scripts/kaggle/make_research_kernels.py gpu_ord3 --slug e2d-gpu-ord3
  python scripts/kaggle/make_research_kernels.py gpu_scale_k --slug e2d-gpu-scale-k
  python scripts/kaggle/make_research_kernels.py gpu_scale_size --slug e2d-gpu-scale-size
  python scripts/kaggle/make_research_kernels.py gpu_scale_moe --slug e2d-gpu-scale-moe
"""
import argparse
import base64
import glob
import json
import os


ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KDIR = os.path.join(ROOT, ".auto", "kernels")
GROUPS = ["reading", "knowledge", "common"]


def _user():
    cfg = os.path.expanduser("~/.kaggle/kaggle.json")
    if os.path.exists(cfg):
        return json.load(open(cfg, encoding="utf-8"))["username"]
    return os.environ["KAGGLE_USERNAME"]


def _write_kernel(slug, code, sources=None, gpu=False):
    user = _user()
    d = os.path.join(KDIR, slug)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "run.py"), "w", encoding="utf-8") as f:
        f.write(code)
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(gpu),
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [f"{user}/{s}" for s in (sources or [])],
        "model_sources": [],
    }
    with open(os.path.join(d, "kernel-metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    print(d)
    return d


def _bundle_files(patterns):
    out = {}
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(ROOT, pat))):
            if os.path.isfile(p):
                rel = os.path.relpath(p, ROOT).replace("\\", "/")
                out[rel] = base64.b64encode(open(p, "rb").read()).decode("ascii")
    return out


HEAD = '''import base64, glob, json, os, subprocess, sys
def sh(c):
    print("+", c, flush=True)
    return subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' peft datasets safetensors accelerate || true")
'''


def build_cpu_cand(cand_name, slug, base_id="LiquidAI/LFM2-1.2B"):
    cand_path = os.path.join(ROOT, ".auto", "candidates", cand_name)
    if not os.path.exists(cand_path):
        raise FileNotFoundError(cand_path)
    files = {
        "e2d/__init__.py": "",
        "e2d/e2d12b/__init__.py": open(os.path.join(ROOT, "e2d/e2d12b/__init__.py"), encoding="utf-8").read(),
        "e2d/e2d12b/light_eval.py": open(os.path.join(ROOT, "e2d/e2d12b/light_eval.py"), encoding="utf-8").read(),
        "e2d/e2d12b/pipeline.py": open(cand_path, encoding="utf-8").read(),
    }
    b64 = {k: base64.b64encode(v.encode("utf-8")).decode("ascii") for k, v in files.items()}
    code = HEAD + f'''FILES = {b64!r}
for rel, data in FILES.items():
    p = os.path.join("/kaggle/tmp", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(base64.b64decode(data))
os.chdir("/kaggle/tmp")
ad = []
for g in {GROUPS!r}:
    hits = glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True)
    ad.append(os.path.dirname(hits[0]) if hits else None)
print("adapters", ad, flush=True)
assert all(ad), f"Missing adapters: {{ad}}"
r = sh(f"python -m e2d.e2d12b.light_eval --base {base_id} --adapters " + ",".join(ad) + " --out /kaggle/working/result.json")
if os.path.exists("/kaggle/working/result.json"):
    d = json.load(open("/kaggle/working/result.json"))
    print("RESJSON", {cand_name!r}, json.dumps(d), flush=True)
print("CAND_DONE", r.returncode, flush=True)
'''
    return _write_kernel(slug, code, sources=["e2d12b-x"], gpu=False)


def build_cpu_base(tier, slug):
    if tier == "small":
        models = ["LiquidAI/LFM2.5-230M", "LiquidAI/LFM2.5-350M", "LiquidAI/LFM2-350M"]
    elif tier == "mid":
        models = ["LiquidAI/LFM2-700M", "LiquidAI/LFM2.5-1.2B-Base"]
    else:
        raise ValueError(f"Unknown tier: {tier}")
    files = {
        "e2d/__init__.py": "",
        "e2d/e2d12b/__init__.py": open(os.path.join(ROOT, "e2d/e2d12b/__init__.py"), encoding="utf-8").read(),
        "e2d/e2d12b/light_eval.py": open(os.path.join(ROOT, "e2d/e2d12b/light_eval.py"), encoding="utf-8").read(),
    }
    b64 = {k: base64.b64encode(v.encode("utf-8")).decode("ascii") for k, v in files.items()}
    code = HEAD + f'''FILES = {b64!r}
for rel, data in FILES.items():
    p = os.path.join("/kaggle/tmp", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(base64.b64decode(data))
os.chdir("/kaggle/tmp")
for mid in {models!r}:
    tag = mid.split("/")[-1]
    out_p = f"/kaggle/working/base_{{tag}}.json"
    sh(f"python -m e2d.e2d12b.light_eval --base {{mid}} --out {{out_p}}")
    if os.path.exists(out_p):
        print("RESJSON", tag, json.dumps(json.load(open(out_p))), flush=True)
print("BASE_LADDER_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=False)


def _unpack_repo_snippet():
    files = _bundle_files([
        "e2d/*.py", "e2d/e2d12b/*.py", "scripts/gpu/*.py", ".auto/candidates/*.py"
    ])
    return f'''FILES = {files!r}
os.chdir("/kaggle/working")
for rel, data in FILES.items():
    p = os.path.join("/kaggle/tmp_repo", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(base64.b64decode(data))
os.chdir("/kaggle/tmp_repo")
'''


def build_gpu_ord1(slug, base_id="LiquidAI/LFM2-1.2B", steps=1500, bs=8, lora=64):
    code = HEAD + _unpack_repo_snippet() + f'''
S = lambda g, gpu: (
    f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/task_sft.py --base {base_id} "
    f"--group {{g}} --steps {steps} --bs {bs} --lora {lora} --save_adapter --save_every 500 "
    f"--hours 4.5 --out /kaggle/working/adapter_{{g}} > /kaggle/working/{{g}}.log 2>&1; "
    f"tail -n 6 /kaggle/working/{{g}}.log"
)
p0 = subprocess.Popen(S("reading", 0) + "; " + S("common", 0), shell=True)
p1 = subprocess.Popen(S("knowledge", 1), shell=True)
p0.wait(); p1.wait()
for g in {GROUPS!r}:
    print("EXPERT_DONE", g, os.path.exists(f"/kaggle/working/adapter_{{g}}/adapter_config.json"), flush=True)

# Merge TA lam=0.5 and save merged fp16 model for HRM-suite eval (0-499 and 500-999)
sys.path.insert(0, "/kaggle/tmp_repo")
import torch
from e2d.e2d12b.pipeline import build
ad = [f"/kaggle/working/adapter_{{g}}" for g in {GROUPS!r}]
m = build({base_id!r}, ad, dtype=torch.float16)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained({base_id!r})
m.save_pretrained("/kaggle/working/merged_ta05")
tok.save_pretrained("/kaggle/working/merged_ta05")
del m; torch.cuda.empty_cache()

tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
def run_eval(model_arg, tag, gpu):
    cmds = []
    for off, split_name in [(0, "vis"), (500, "hid")]:
        out_p = f"/kaggle/working/{{tag}}_{{split_name}}.eval.json"
        cmds.append(
            f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/evaluate.py {{model_arg}} "
            f"--tasks {{tasks}} --limit 500 --offset {{off}} --mmlu_n 500 --out {{out_p}}"
        )
    return "; ".join(cmds)

e0 = subprocess.Popen(run_eval("/kaggle/working/merged_ta05", "ta05", 0), shell=True)
e1 = subprocess.Popen(run_eval({base_id!r}, "base", 1), shell=True)
e0.wait(); e1.wait()
for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
sh("rm -rf /kaggle/working/merged_ta05")
print("ORD1_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_gpu_ord2(slug, ord1_slug="e2d-gpu-ord1", base_id="LiquidAI/LFM2-1.2B"):
    code = HEAD + _unpack_repo_snippet() + f'''
import shutil, importlib.util, torch
from transformers import AutoTokenizer
sys.path.insert(0, "/kaggle/tmp_repo")
ad = []
for g in {GROUPS!r}:
    hits = glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True)
    ad.append(os.path.dirname(hits[0]))
r500_hits = glob.glob("/kaggle/input/**/adapter_reading_step500/adapter_config.json", recursive=True)
ad_r500 = [os.path.dirname(r500_hits[0]), ad[1], ad[2]] if r500_hits else None
print("adapters", ad, "r500", bool(ad_r500), flush=True)
tok = AutoTokenizer.from_pretrained({base_id!r})

def build_dir(cand_rel, tag, adapters_use):
    spec = importlib.util.spec_from_file_location("cand", f"/kaggle/tmp_repo/{{cand_rel}}")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    out_dir = f"/kaggle/working/model_{{tag}}"
    m = mod.build({base_id!r}, adapters_use, dtype=torch.float16)
    m.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    del m; torch.cuda.empty_cache()
    return out_dir

def eval_cmd(out_dir, tag, gpu):
    tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
    cmds = []
    for off, split_name in [(0, "vis"), (500, "hid")]:
        out_p = f"/kaggle/working/{{tag}}_{{split_name}}.eval.json"
        cmds.append(f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/evaluate.py {{out_dir}} --tasks {{tasks}} --limit 500 --offset {{off}} --mmlu_n 500 --out {{out_p}}")
    return " ; ".join(cmds)

# Pair 1: KnOTS (GPU0) + WUDI (GPU1)
d_knots = build_dir(".auto/candidates/09_knots.py", "knots", ad)
d_wudi = build_dir(".auto/candidates/11_wudi.py", "wudi", ad)
p0 = subprocess.Popen(eval_cmd(d_knots, "knots", 0), shell=True)
p1 = subprocess.Popen(eval_cmd(d_wudi, "wudi", 1), shell=True)
p0.wait(); p1.wait()
shutil.rmtree(d_knots, ignore_errors=True); shutil.rmtree(d_wudi, ignore_errors=True)

# Pair 2: OrthoMerge (GPU0) + reading@500 TA (GPU1, overtraining-interference test)
d_ortho = build_dir(".auto/candidates/13_orthomerge.py", "ortho", ad)
p0 = subprocess.Popen(eval_cmd(d_ortho, "ortho", 0), shell=True)
p1 = None
d_r500 = None
if ad_r500:
    d_r500 = build_dir("e2d/e2d12b/pipeline.py", "ta05_r500", ad_r500)
    p1 = subprocess.Popen(eval_cmd(d_r500, "ta05_r500", 1), shell=True)
p0.wait()
if p1: p1.wait()
shutil.rmtree(d_ortho, ignore_errors=True)
if d_r500: shutil.rmtree(d_r500, ignore_errors=True)

for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
print("ORD2_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[ord1_slug], gpu=True)


def build_gpu_ord3(slug, ord1_slug="e2d-gpu-ord1", base_id="LiquidAI/LFM2-1.2B"):
    code = HEAD + _unpack_repo_snippet() + f'''
import importlib.util, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
sys.path.insert(0, "/kaggle/tmp_repo")
from e2d.e2d12b.pipeline import build, load_branch, tau

ad = []
for g in {GROUPS!r}:
    hits = glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True)
    ad.append(os.path.dirname(hits[0]))
print("adapters", ad, flush=True)

spec = importlib.util.spec_from_file_location("dist", "/kaggle/tmp_repo/.auto/candidates/07_distill.py")
dist = importlib.util.module_from_spec(spec); spec.loader.exec_module(dist)
tok = AutoTokenizer.from_pretrained({base_id!r})
xs = dist._contexts()
branches = [load_branch(d) for d in ad]
m = build({base_id!r}, ad, dtype=torch.float32).to("cuda:0")
teachers = []
with torch.no_grad():
    for idx, b in enumerate(branches):
        dev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        t = AutoModelForCausalLM.from_pretrained({base_id!r}, dtype=torch.float16).to(dev)
        sd = dict(t.named_parameters())
        for k in b: sd[k].data.add_(tau(b, k).to(sd[k].dtype).to(dev))
        teachers.append(t.eval())

m.config.use_cache = False
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})
m.enable_input_require_grads()
m.train()
pm = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", exclude_modules=["lm_head"]))
params = [q for q in pm.parameters() if q.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4)
scaler = torch.amp.GradScaler("cuda")
STEPS, BS, CTX = 600, 8, 256
for step in range(STEPS):
    loss_v = 0.0
    for j in range(BS):
        x = xs[(step * BS + j) % len(xs)]
        ids = torch.tensor([tok(x)["input_ids"][-CTX:]])
        with torch.no_grad():
            p_ens = sum(F.softmax(t(input_ids=ids.to(next(t.parameters()).device)).logits.float(), -1).to("cuda:0") for t in teachers) / len(teachers)
        with torch.autocast("cuda", dtype=torch.float16):
            logq = F.log_softmax(pm(input_ids=ids.to("cuda:0")).logits.float(), -1)
            loss = (p_ens * (p_ens.clamp_min(1e-12).log() - logq)).sum(-1).mean() / BS
        scaler.scale(loss).backward(); loss_v += loss.item()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    if (step + 1) % 100 == 0: print("distill step", step + 1, "kl", round(loss_v, 4), flush=True)
del teachers; torch.cuda.empty_cache()
m = pm.merge_and_unload().eval()
m.save_pretrained("/kaggle/working/model_distill"); tok.save_pretrained("/kaggle/working/model_distill")
del m; torch.cuda.empty_cache()
tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
for off, split_name in [(0, "vis"), (500, "hid")]:
    out_p = f"/kaggle/working/distill_{{split_name}}.eval.json"
    sh(f"CUDA_VISIBLE_DEVICES=0 python scripts/gpu/evaluate.py /kaggle/working/model_distill --tasks {{tasks}} --limit 500 --offset {{off}} --mmlu_n 500 --out {{out_p}}")
sh("rm -rf /kaggle/working/model_distill")
for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
print("ORD3_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[ord1_slug], gpu=True)


SCALE_K_CONFIGS = {
    "K2": ["k2_rc", "knowledge"],
    "K3": ["reading", "knowledge", "common"],
    "K4": ["reading", "k4_sci", "k4_mmlu", "common"],
    "K6": ["reading", "k6_arc", "k6_obqa_sciq", "k4_mmlu", "k6_wg", "k6_hs"],
    "K8": ["reading", "k8_arce", "k8_arcc", "k8_obqa", "k8_sciq", "k4_mmlu", "k6_wg", "k6_hs"],
    "K12": ["reading", "k8_arce", "k8_arcc", "k8_obqa", "k8_sciq", "k4_mmlu", "k6_wg", "k6_hs", "reading_x", "qasc", "csqa", "boolq_np"],
}


def build_gpu_scale_k(slug, base_id="LiquidAI/LFM2-1.2B", steps=300, bs=4, lora=16):
    configs = SCALE_K_CONFIGS
    code = HEAD + _unpack_repo_snippet() + f'''
configs = {configs!r}
all_groups = sorted(set(g for gs in configs.values() for g in gs))
cmds = [(g, f"python scripts/gpu/task_sft.py --base {base_id} --group {{g}} --steps {steps} --bs {bs} --lora {lora} --save_adapter --hours 2.0 --out /kaggle/working/ad_{{g}} > /kaggle/working/train_{{g}}.log 2>&1") for g in all_groups]
g0 = [c for idx, c in enumerate(cmds) if idx % 2 == 0]
g1 = [c for idx, c in enumerate(cmds) if idx % 2 == 1]
p0 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=0 {{cmd}}" for _, cmd in g0), shell=True)
p1 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=1 {{cmd}}" for _, cmd in g1), shell=True)
p0.wait(); p1.wait()
for g in all_groups:
    print("GROUP_DONE", g, os.path.exists(f"/kaggle/working/ad_{{g}}/adapter_config.json"), flush=True)

sys.path.insert(0, "/kaggle/tmp_repo")
import math, torch
from e2d.e2d12b.pipeline import load_branch, tau
loaded = {{g: load_branch(f"/kaggle/working/ad_{{g}}") for g in all_groups}}
stats = {{}}
for kname, gs in configs.items():
    keys = sorted(loaded[gs[0]].keys())
    # Flatten sampled linear keys for fast cosine/norm interference diagnostics
    vecs = []
    for g in gs:
        parts = [tau(loaded[g], k).flatten() for k in keys[::4]]
        vecs.append(torch.cat(parts))
    norms = [float(v.norm().item()) for v in vecs]
    cos_vals = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            c = torch.nn.functional.cosine_similarity(vecs[i][None], vecs[j][None]).item()
            cos_vals.append(abs(float(c)))
    stats[kname] = {{
        "K": len(gs),
        "mean_norm": round(sum(norms) / len(norms), 4),
        "mean_abs_cos": round(sum(cos_vals) / max(1, len(cos_vals)), 6),
        "max_abs_cos": round(max(cos_vals, default=0.0), 6),
    }}
print("RESJSON interference_stats", json.dumps(stats), flush=True)
print("SCALE_K_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_gpu_scale_size(slug, steps=300, bs=4, lora=16):
    models = ["LiquidAI/LFM2.5-230M", "LiquidAI/LFM2.5-350M", "LiquidAI/LFM2-700M"]
    code = HEAD + _unpack_repo_snippet() + f'''
for mid in {models!r}:
    tag = mid.split("/")[-1]
    def cmd(g, gpu):
        return f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/task_sft.py --base {{mid}} --group {{g}} --steps {steps} --bs {bs} --lora {lora} --save_adapter --hours 1.5 --out /kaggle/working/{{tag}}_ad_{{g}} > /kaggle/working/{{tag}}_{{g}}.log 2>&1"
    p0 = subprocess.Popen(cmd("reading", 0) + "; " + cmd("common", 0), shell=True)
    p1 = subprocess.Popen(cmd("knowledge", 1), shell=True)
    p0.wait(); p1.wait()
    for g in {GROUPS!r}:
        print("SIZE_EXPERT_DONE", tag, g, os.path.exists(f"/kaggle/working/{{tag}}_ad_{{g}}/adapter_config.json"), flush=True)
print("SCALE_SIZE_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_cpu_eval_scale_k(slug, source_slug="e2d-gpu-scale-k", k_list="K2,K3,K4", merge_mode="ta05", base_id="LiquidAI/LFM2-1.2B"):
    ks = [x.strip() for x in k_list.split(",") if x.strip()]
    configs = {k: SCALE_K_CONFIGS[k] for k in ks}
    files = _bundle_files(["e2d/e2d12b/*.py", ".auto/candidates/11_wudi.py", ".auto/candidates/09_knots.py"])
    files_b64 = {"e2d/__init__.py": base64.b64encode(b"").decode("ascii"), **files}
    code = HEAD + f'''FILES = {files_b64!r}
for rel, data in FILES.items():
    p = os.path.join("/kaggle/tmp", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(base64.b64decode(data))
os.chdir("/kaggle/tmp")
sys.path.insert(0, "/kaggle/tmp")
import importlib.util, statistics, time, torch
from transformers import AutoTokenizer
import e2d.e2d12b.light_eval as le
import e2d.e2d12b.pipeline as pl

if {merge_mode!r} == "wudi":
    spec = importlib.util.spec_from_file_location("wudi", "/kaggle/tmp/.auto/candidates/11_wudi.py")
    builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
elif {merge_mode!r} == "knots":
    spec = importlib.util.spec_from_file_location("knots", "/kaggle/tmp/.auto/candidates/09_knots.py")
    builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
else:
    builder = pl

torch.set_num_threads(os.cpu_count() or 4)
tok = AutoTokenizer.from_pretrained({base_id!r})
for kname, gs in {configs!r}.items():
    ads = []
    for g in gs:
        hits = glob.glob(f"/kaggle/input/**/ad_{{g}}/adapter_config.json", recursive=True)
        ads.append(os.path.dirname(hits[0]))
    if {merge_mode!r} == "ta_scaled":
        builder.LAM = 1.5 / len(gs)
    elif {merge_mode!r} == "ta05":
        builder.LAM = 0.5
    t0 = time.time()
    m = builder.build({base_id!r}, ads, dtype=torch.float32)
    per_seed, mu, sd, n = le.run(m, tok)
    dt = time.time() - t0
    del m
    res = {{"kname": kname, "K": len(gs), "merge": {merge_mode!r}, "lam": getattr(builder, "LAM", None), "per_seed": per_seed, "score": mu, "std": sd, "time_s": dt, "items": n}}
    json.dump(res, open(f"/kaggle/working/{{kname}}_{merge_mode}.json", "w"), indent=1)
    print("RESJSON", f"{{kname}}_{merge_mode}", json.dumps(res), flush=True)
print("CPU_EVAL_SCALE_K_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[source_slug], gpu=False)


def build_cpu_eval_scale_size(slug, source_slug="e2d-gpu-scale-size"):
    models = ["LiquidAI/LFM2.5-230M", "LiquidAI/LFM2.5-350M", "LiquidAI/LFM2-700M"]
    files = _bundle_files(["e2d/e2d12b/*.py"])
    files_b64 = {"e2d/__init__.py": base64.b64encode(b"").decode("ascii"), **files}
    code = HEAD + f'''FILES = {files_b64!r}
for rel, data in FILES.items():
    p = os.path.join("/kaggle/tmp", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(base64.b64decode(data))
os.chdir("/kaggle/tmp")
sys.path.insert(0, "/kaggle/tmp")
import time, torch
from transformers import AutoTokenizer
import e2d.e2d12b.light_eval as le
import e2d.e2d12b.pipeline as pl

torch.set_num_threads(os.cpu_count() or 4)
for mid in {models!r}:
    tag = mid.split("/")[-1]
    ads = []
    for g in {GROUPS!r}:
        hits = glob.glob(f"/kaggle/input/**/{{tag}}_ad_{{g}}/adapter_config.json", recursive=True)
        ads.append(os.path.dirname(hits[0]))
    tok = AutoTokenizer.from_pretrained(mid)
    t0 = time.time()
    m = pl.build(mid, ads, dtype=torch.float32)
    per_seed, mu, sd, n = le.run(m, tok)
    dt = time.time() - t0
    del m
    res = {{"base": mid, "tag": tag, "per_seed": per_seed, "score": mu, "std": sd, "time_s": dt, "items": n}}
    json.dump(res, open(f"/kaggle/working/{{tag}}_ta05.json", "w"), indent=1)
    print("RESJSON", f"{{tag}}_ta05", json.dumps(res), flush=True)
print("CPU_EVAL_SCALE_SIZE_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[source_slug], gpu=False)


def build_gpu_scale_moe(slug, scale_k_slug="e2d-gpu-scale-k", base_id="LiquidAI/LFM2-1.2B", router_steps=400):
    configs = {
        "K3": ["reading", "knowledge", "common"],
        "K4": ["reading", "k4_sci", "k4_mmlu", "common"],
        "K6": ["reading", "k6_arc", "k6_obqa_sciq", "k4_mmlu", "k6_wg", "k6_hs"],
    }
    tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
    code = HEAD + _unpack_repo_snippet() + f'''
import shutil, threading, torch
from transformers import AutoTokenizer
sys.path.insert(0, "/kaggle/tmp_repo")
from e2d.e2d12b.pipeline import build
tok = AutoTokenizer.from_pretrained({base_id!r})
tasks = {tasks!r}
build_lock = threading.Lock()

def get_ads(gs):
    out = []
    for g in gs:
        hits = glob.glob(f"/kaggle/input/**/ad_{{g}}/adapter_config.json", recursive=True)
        out.append(os.path.dirname(hits[0]))
    return out

def run_one(tag, gs, gpu):
    ads = get_ads(gs)
    mdir = f"/kaggle/working/dense_{{tag}}"
    with build_lock:
        m = build({base_id!r}, ads, dtype=torch.float16)
        m.save_pretrained(mdir); tok.save_pretrained(mdir)
        del m
    sh(f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/evaluate.py {{mdir}} --tasks {{tasks}} --limit 500 --offset 0 --mmlu_n 500 --out /kaggle/working/{{tag}}_dense_vis.eval.json")
    shutil.rmtree(mdir, ignore_errors=True)
    pt_out = f"/kaggle/working/btx_{{tag}}"
    sh(f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/task_sft.py --base {base_id} --btx_adapters " + ",".join(ads) + f" --btx_base {base_id} --group all --top_k 2 --steps {router_steps} --bs 4 --out {{pt_out}} > /kaggle/working/btx_{{tag}}.log 2>&1; tail -n 5 /kaggle/working/btx_{{tag}}.log")
    sh(f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/evaluate.py {{pt_out}}.pt --tasks {{tasks}} --limit 500 --offset 0 --mmlu_n 500 --out /kaggle/working/{{tag}}_moe_vis.eval.json")

def run_list(items, gpu):
    for tag, gs in items:
        run_one(tag, gs, gpu)

cfgs = {configs!r}
t0 = threading.Thread(target=run_list, args=([("K3", cfgs["K3"]), ("K6", cfgs["K6"])], 0))
t1 = threading.Thread(target=run_list, args=([("K4", cfgs["K4"])], 1))
t0.start(); t1.start(); t0.join(); t1.join()
for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
print("SCALE_MOE_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[scale_k_slug], gpu=True)


def build_gpu_scale_26b(slug, steps=300, bs=4, lora=16):
    models = ["LiquidAI/LFM2.5-1.2B-Base", "LiquidAI/LFM2.5-2.6B"]
    code = HEAD + _unpack_repo_snippet() + f'''
import shutil, torch
from transformers import AutoTokenizer
sys.path.insert(0, "/kaggle/tmp_repo")
from e2d.e2d12b.pipeline import build
tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"

for mid in {models!r}:
    tag = mid.split("/")[-1]
    def cmd(g, gpu):
        return (f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/task_sft.py --base {{mid}} --group {{g}} "
                f"--steps {steps} --bs {bs} --lora {lora} --fp16_base --save_adapter --hours 2.0 "
                f"--out /kaggle/working/{{tag}}_ad_{{g}} > /kaggle/working/{{tag}}_{{g}}.log 2>&1; tail -n 4 /kaggle/working/{{tag}}_{{g}}.log")
    p0 = subprocess.Popen(cmd("reading", 0) + "; " + cmd("common", 0), shell=True)
    p1 = subprocess.Popen(cmd("knowledge", 1), shell=True)
    p0.wait(); p1.wait()
    ads = [f"/kaggle/working/{{tag}}_ad_{{g}}" for g in {GROUPS!r}]
    mdir = f"/kaggle/working/merged_{{tag}}"
    tok = AutoTokenizer.from_pretrained(mid)
    m = build(mid, ads, dtype=torch.float16)
    m.save_pretrained(mdir); tok.save_pretrained(mdir)
    del m; torch.cuda.empty_cache()
    e0 = subprocess.Popen(f"CUDA_VISIBLE_DEVICES=0 python scripts/gpu/evaluate.py {{mid}} --tasks {{tasks}} --limit 500 --offset 0 --mmlu_n 500 --out /kaggle/working/{{tag}}_base_vis.eval.json", shell=True)
    e1 = subprocess.Popen(f"CUDA_VISIBLE_DEVICES=1 python scripts/gpu/evaluate.py {{mdir}} --tasks {{tasks}} --limit 500 --offset 0 --mmlu_n 500 --out /kaggle/working/{{tag}}_ta05_vis.eval.json", shell=True)
    e0.wait(); e1.wait()
    shutil.rmtree(mdir, ignore_errors=True)
for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
print("SCALE_26B_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_gpu_osrm_k6(slug, base_id="LiquidAI/LFM2-1.2B", steps=300, bs=4, lora=16):
    gs = SCALE_K_CONFIGS["K6"]
    code = HEAD + _unpack_repo_snippet() + f'''
from transformers import AutoModelForCausalLM, AutoTokenizer
# Warm HF cache serially before parallel workers to avoid concurrent cache contention
AutoTokenizer.from_pretrained({base_id!r})
del_m = AutoModelForCausalLM.from_pretrained({base_id!r})
del del_m
gs = {gs!r}
cmds = [(g, f"python scripts/gpu/task_sft.py --base {base_id} --group {{g}} --steps {steps} --bs {bs} --lora {lora} --orth_a_slot {{idx}}/6 --save_adapter --hours 1.5 --out /kaggle/working/ad_{{g}} > /kaggle/working/train_{{g}}.log 2>&1") for idx, g in enumerate(gs)]
g0 = [c for idx, c in enumerate(cmds) if idx % 2 == 0]
g1 = [c for idx, c in enumerate(cmds) if idx % 2 == 1]
p0 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=0 {{cmd}}" for _, cmd in g0), shell=True)
p1 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=1 {{cmd}}" for _, cmd in g1), shell=True)
p0.wait(); p1.wait()
for idx, (g, cmd) in enumerate(cmds):
    ok = os.path.exists(f"/kaggle/working/ad_{{g}}/adapter_config.json")
    if not ok:
        print("OSRM_RETRY", g, flush=True)
        sh(f"tail -n 20 /kaggle/working/train_{{g}}.log")
        sh(f"CUDA_VISIBLE_DEVICES=0 {{cmd}}")
        ok = os.path.exists(f"/kaggle/working/ad_{{g}}/adapter_config.json")
        if not ok:
            sh(f"tail -n 20 /kaggle/working/train_{{g}}.log")
    print("OSRM_DONE", g, ok, flush=True)
sys.path.insert(0, "/kaggle/tmp_repo")
import torch
from e2d.e2d12b.pipeline import load_branch, tau
loaded = {{g: load_branch(f"/kaggle/working/ad_{{g}}") for g in gs}}
keys = sorted(loaded[gs[0]].keys())
vecs = [torch.cat([tau(loaded[g], k).flatten() for k in keys[::4]]) for g in gs]
norms = [float(v.norm().item()) for v in vecs]
cos_vals = [abs(float(torch.nn.functional.cosine_similarity(vecs[i][None], vecs[j][None]).item())) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
print("RESJSON osrm_k6_stats", json.dumps({{"K": 6, "mean_norm": round(sum(norms)/len(norms), 4), "mean_abs_cos": round(sum(cos_vals)/len(cos_vals), 6), "max_abs_cos": round(max(cos_vals), 6)}}), flush=True)
print("OSRM_K6_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_gpu_confirm_k6(slug, base_id="LiquidAI/LFM2-1.2B", steps=1500, bs=8, lora=64):
    gs = SCALE_K_CONFIGS["K6"]
    tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
    code = HEAD + _unpack_repo_snippet() + f'''
import importlib.util, shutil, threading, torch
from transformers import AutoTokenizer
sys.path.insert(0, "/kaggle/tmp_repo")
gs = {gs!r}
cmds = [(g, f"python scripts/gpu/task_sft.py --base {base_id} --group {{g}} --steps {steps} --bs {bs} --lora {lora} --save_adapter --hours 3.2 --out /kaggle/working/ad_{{g}} > /kaggle/working/{{g}}.log 2>&1; tail -n 4 /kaggle/working/{{g}}.log") for g in gs]
g0 = [c for idx, c in enumerate(cmds) if idx % 2 == 0]
g1 = [c for idx, c in enumerate(cmds) if idx % 2 == 1]
p0 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=0 {{cmd}}" for _, cmd in g0), shell=True)
p1 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=1 {{cmd}}" for _, cmd in g1), shell=True)
p0.wait(); p1.wait()
ads = [f"/kaggle/working/ad_{{g}}" for g in gs]
for g in gs:
    print("CONFIRM_K6_AD", g, os.path.exists(f"/kaggle/working/ad_{{g}}/adapter_config.json"), flush=True)

tok = AutoTokenizer.from_pretrained({base_id!r})
tasks = {tasks!r}
build_lock = threading.Lock()

def eval_variant(cand_rel, tag, lam_override, gpu, splits):
    spec = importlib.util.spec_from_file_location("m", f"/kaggle/tmp_repo/{{cand_rel}}")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    if lam_override is not None:
        mod.LAM = lam_override
    mdir = f"/kaggle/working/m_{{tag}}"
    with build_lock:
        m = mod.build({base_id!r}, ads, dtype=torch.float16)
        m.save_pretrained(mdir); tok.save_pretrained(mdir)
        del m
    for off, lim, sp in splits:
        out_p = f"/kaggle/working/{{tag}}_{{sp}}.eval.json"
        sh(f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/evaluate.py {{mdir}} --tasks {{tasks}} --limit {{lim}} --offset {{off}} --mmlu_n {{lim}} --out {{out_p}}")
    shutil.rmtree(mdir, ignore_errors=True)

splits = [(0, 500, "vis"), (500, 500, "hid")]
if "2.5" in {base_id!r}:
    splits.append((1000, 1000, "split3"))

def w0():
    eval_variant("e2d/e2d12b/pipeline.py", "k6_ta05", 0.5, 0, splits)
    eval_variant(".auto/candidates/11_wudi.py", "k6_wudi065", 0.65, 0, splits)
def w1():
    eval_variant(".auto/candidates/09_knots.py", "k6_knots", None, 1, splits)
    eval_variant(".auto/candidates/11_wudi.py", "k6_wudi10", 1.0, 1, splits)

t0 = threading.Thread(target=w0); t1 = threading.Thread(target=w1)
t0.start(); t1.start(); t0.join(); t1.join()
for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
print("CONFIRM_K6_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_gpu_confirm_700m(slug, base_id="LiquidAI/LFM2-700M", steps=1500, bs=8, lora=64):
    tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
    code = HEAD + _unpack_repo_snippet() + f'''
import importlib.util, shutil, threading, torch
from transformers import AutoTokenizer
sys.path.insert(0, "/kaggle/tmp_repo")
S = lambda g, gpu: (
    f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/task_sft.py --base {base_id} "
    f"--group {{g}} --steps {steps} --bs {bs} --lora {lora} --save_adapter "
    f"--hours 3.5 --out /kaggle/working/ad_{{g}} > /kaggle/working/{{g}}.log 2>&1; tail -n 4 /kaggle/working/{{g}}.log"
)
p0 = subprocess.Popen(S("reading", 0) + "; " + S("common", 0), shell=True)
p1 = subprocess.Popen(S("knowledge", 1), shell=True)
p0.wait(); p1.wait()
ads = [f"/kaggle/working/ad_{{g}}" for g in {GROUPS!r}]
tok = AutoTokenizer.from_pretrained({base_id!r})
tasks = {tasks!r}
build_lock = threading.Lock()

def run_eval_model(model_arg, tag, gpu):
    for off, sp in [(0, "vis"), (500, "hid")]:
        sh(f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/evaluate.py {{model_arg}} --tasks {{tasks}} --limit 500 --offset {{off}} --mmlu_n 500 --out /kaggle/working/{{tag}}_{{sp}}.eval.json")

def run_cand(cand_rel, tag, gpu):
    spec = importlib.util.spec_from_file_location("m", f"/kaggle/tmp_repo/{{cand_rel}}")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mdir = f"/kaggle/working/m_{{tag}}"
    with build_lock:
        m = mod.build({base_id!r}, ads, dtype=torch.float16)
        m.save_pretrained(mdir); tok.save_pretrained(mdir)
        del m
    run_eval_model(mdir, tag, gpu)
    shutil.rmtree(mdir, ignore_errors=True)

t0 = threading.Thread(target=lambda: (run_eval_model({base_id!r}, "base700m", 0), run_cand(".auto/candidates/09_knots.py", "knots700m", 0)))
t1 = threading.Thread(target=lambda: run_cand("e2d/e2d12b/pipeline.py", "ta05_700m", 1))
t0.start(); t1.start(); t0.join(); t1.join()
for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
print("CONFIRM_700M_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_gpu_scale_k12(slug, base_id="LiquidAI/LFM2-1.2B", steps=300, bs=4, lora=16):
    gs = SCALE_K_CONFIGS["K12"]
    code = HEAD + _unpack_repo_snippet() + f'''
gs = {gs!r}
cmds = [(g, f"python scripts/gpu/task_sft.py --base {base_id} --group {{g}} --steps {steps} --bs {bs} --lora {lora} --save_adapter --hours 2.0 --out /kaggle/working/ad_{{g}} > /kaggle/working/train_{{g}}.log 2>&1") for g in gs]
g0 = [c for idx, c in enumerate(cmds) if idx % 2 == 0]
g1 = [c for idx, c in enumerate(cmds) if idx % 2 == 1]
p0 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=0 {{cmd}}" for _, cmd in g0), shell=True)
p1 = subprocess.Popen(" ; ".join(f"CUDA_VISIBLE_DEVICES=1 {{cmd}}" for _, cmd in g1), shell=True)
p0.wait(); p1.wait()
for g in gs:
    print("K12_DONE", g, os.path.exists(f"/kaggle/working/ad_{{g}}/adapter_config.json"), flush=True)
sys.path.insert(0, "/kaggle/tmp_repo")
import torch
from e2d.e2d12b.pipeline import load_branch, tau
loaded = {{g: load_branch(f"/kaggle/working/ad_{{g}}") for g in gs}}
keys = sorted(loaded[gs[0]].keys())
vecs = [torch.cat([tau(loaded[g], k).flatten() for k in keys[::4]]) for g in gs]
norms = [float(v.norm().item()) for v in vecs]
cos_vals = [abs(float(torch.nn.functional.cosine_similarity(vecs[i][None], vecs[j][None]).item())) for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
print("RESJSON k12_stats", json.dumps({{"K": 12, "mean_norm": round(sum(norms)/len(norms), 4), "mean_abs_cos": round(sum(cos_vals)/len(cos_vals), 6), "max_abs_cos": round(max(cos_vals), 6)}}), flush=True)
print("SCALE_K12_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def build_gpu_confirm_26b(slug, base_id="LiquidAI/LFM2.5-2.6B", steps=1000, bs=8, lora=32):
    tasks = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
    code = HEAD + _unpack_repo_snippet() + f'''
import importlib.util, shutil, threading, torch
from transformers import AutoTokenizer
sys.path.insert(0, "/kaggle/tmp_repo")
S = lambda g, gpu: (
    f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/task_sft.py --base {base_id} "
    f"--group {{g}} --steps {steps} --bs {bs} --lora {lora} --fp16_base --save_adapter "
    f"--hours 4.0 --out /kaggle/working/ad_{{g}} > /kaggle/working/{{g}}.log 2>&1; tail -n 4 /kaggle/working/{{g}}.log"
)
p0 = subprocess.Popen(S("reading", 0) + "; " + S("common", 0), shell=True)
p1 = subprocess.Popen(S("knowledge", 1), shell=True)
p0.wait(); p1.wait()
ads = [f"/kaggle/working/ad_{{g}}" for g in {GROUPS!r}]
tok = AutoTokenizer.from_pretrained({base_id!r})
tasks = {tasks!r}
build_lock = threading.Lock()

def run_cand(cand_rel, tag, lam_ov, gpu):
    spec = importlib.util.spec_from_file_location("m", f"/kaggle/tmp_repo/{{cand_rel}}")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    if lam_ov is not None:
        mod.LAM = lam_ov
    mdir = f"/kaggle/working/m_{{tag}}"
    with build_lock:
        m = mod.build({base_id!r}, ads, dtype=torch.float16)
        m.save_pretrained(mdir); tok.save_pretrained(mdir)
        del m
    for off, sp in [(0, "vis"), (500, "hid")]:
        sh(f"CUDA_VISIBLE_DEVICES={{gpu}} python scripts/gpu/evaluate.py {{mdir}} --tasks {{tasks}} --limit 500 --offset {{off}} --mmlu_n 500 --out /kaggle/working/{{tag}}_{{sp}}.eval.json")
    shutil.rmtree(mdir, ignore_errors=True)

t0 = threading.Thread(target=lambda: (run_cand("e2d/e2d12b/pipeline.py", "ta05_26b", 0.5, 0), run_cand(".auto/candidates/11_wudi.py", "wudi065_26b", 0.65, 0)))
t1 = threading.Thread(target=lambda: run_cand(".auto/candidates/09_knots.py", "knots_26b", None, 1))
t0.start(); t1.start(); t0.join(); t1.join()
for f in sorted(glob.glob("/kaggle/working/*.eval.json")):
    print("RESJSON", os.path.basename(f), json.dumps(json.load(open(f))), flush=True)
print("CONFIRM_26B_DONE", flush=True)
'''
    return _write_kernel(slug, code, sources=[], gpu=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=[
        "cpu_cand", "cpu_base", "cpu_eval_scale_k", "cpu_eval_scale_size",
        "gpu_ord1", "gpu_ord2", "gpu_ord3",
        "gpu_scale_k", "gpu_scale_size", "gpu_scale_moe", "gpu_scale_26b", "gpu_osrm_k6",
        "gpu_confirm_k6", "gpu_confirm_700m", "gpu_scale_k12", "gpu_confirm_26b",
    ])
    p.add_argument("--slug", required=True)
    p.add_argument("--cand", default="11_wudi.py")
    p.add_argument("--tier", default="small")
    p.add_argument("--base", default="LiquidAI/LFM2-1.2B")
    p.add_argument("--source_slug", default="e2d-gpu-ord1")
    p.add_argument("--k_list", default="K2,K3,K4")
    p.add_argument("--merge", default="ta05")
    a = p.parse_args()
    if a.mode == "cpu_cand":
        build_cpu_cand(a.cand, a.slug, a.base)
    elif a.mode == "cpu_base":
        build_cpu_base(a.tier, a.slug)
    elif a.mode == "cpu_eval_scale_k":
        build_cpu_eval_scale_k(a.slug, a.source_slug, a.k_list, a.merge, a.base)
    elif a.mode == "cpu_eval_scale_size":
        build_cpu_eval_scale_size(a.slug, a.source_slug)
    elif a.mode == "gpu_ord1":
        build_gpu_ord1(a.slug, a.base)
    elif a.mode == "gpu_ord2":
        build_gpu_ord2(a.slug, a.source_slug, a.base)
    elif a.mode == "gpu_ord3":
        build_gpu_ord3(a.slug, a.source_slug, a.base)
    elif a.mode == "gpu_scale_k":
        build_gpu_scale_k(a.slug, a.base)
    elif a.mode == "gpu_scale_size":
        build_gpu_scale_size(a.slug)
    elif a.mode == "gpu_scale_moe":
        build_gpu_scale_moe(a.slug, a.source_slug, a.base)
    elif a.mode == "gpu_scale_26b":
        build_gpu_scale_26b(a.slug)
    elif a.mode == "gpu_osrm_k6":
        build_gpu_osrm_k6(a.slug, a.base)
    elif a.mode == "gpu_confirm_k6":
        build_gpu_confirm_k6(a.slug, a.base)
    elif a.mode == "gpu_confirm_700m":
        build_gpu_confirm_700m(a.slug, a.base)
    elif a.mode == "gpu_scale_k12":
        build_gpu_scale_k12(a.slug, a.base)
    elif a.mode == "gpu_confirm_26b":
        build_gpu_confirm_26b(a.slug, a.base)


if __name__ == "__main__":
    main()
