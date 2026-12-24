"""Kaggle CPU kernels for the E2D-1.2B autoresearch session (no GPU; GPU ideas go to .auto/gpu_queue.md).
  experts : python scripts/kaggle/make_e2d12b_kernel.py experts            -> e2d12b-x (GPU, all three branches)
  measure : python scripts/kaggle/make_e2d12b_kernel.py measure --hash H [--mode base]
The measure kernel embeds the CURRENT e2d/e2d12b/*.py (so an uncommitted candidate is measured exactly as written) and
reads the three expert adapters through kernel_sources. Username comes from ~/.kaggle/kaggle.json (never committed)."""
import argparse, base64, glob, json, os
p = argparse.ArgumentParser(); p.add_argument("mode", choices=["experts", "experts_cpu", "measure", "distill", "mtl", "evalgpu", "audit", "true"]); p.add_argument("--hash", default="")
p.add_argument("--kind", default="pipeline", choices=["pipeline", "base", "full", "fullbase"]); p.add_argument("--src", default="e2d12b-x"); p.add_argument("--steps", type=int, default=150)
p.add_argument("--lora", type=int, default=16); p.add_argument("--extra", default=""); p.add_argument("--bs", type=int, default=4); p.add_argument("--slug", default="e2d12b-x"); p.add_argument("--groups", default="reading,knowledge,common"); p.add_argument("--variants", default="out:;depth:4,8,12", help="distill: kind:layers;kind:layers (one per GPU)"); p.add_argument("--ranks", default="64,192", help="mtl: LoRA ranks, one per GPU"); p.add_argument("--models", default="", help="evalgpu: id[|flags],id;id,... one group per GPU (a single group gets both GPUs)")
p.add_argument("--branch", default="autoresearch/e2d-1.2b"); p.add_argument("--recipe", default="", help="true mode: embed this file as e2d/e2dtrue/recipe.py"); p.add_argument("--cpu", action="store_true", help="true mode: run on a CPU session (exact merges and single members; no healing)"); p.add_argument("--tasks", default="arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"); p.add_argument("--splits", default="visible,hidden"); p.add_argument("--script", default="evaluate.py", choices=["evaluate.py", "gen_eval.py"]); p.add_argument("--limit", type=int, default=500); p.add_argument("--base", default="LiquidAI/LFM2-1.2B")
a = p.parse_args()
U = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
KD = os.path.join(R, ".auto", "kernels"); GROUPS = ["reading", "knowledge", "common"]


def write(slug, code, sources, gpu=False):
    d = os.path.join(KD, slug); os.makedirs(d, exist_ok=True); open(f"{d}/run.py", "w").write(code)
    json.dump({"id": f"{U}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": gpu, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
               "competition_sources": [], "kernel_sources": [f"{U}/{s}" for s in sources], "model_sources": []},
              open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print(d)


HEAD = '''import os, subprocess, json, glob, base64, sys
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' peft || true")
'''
GS = a.groups.split(",")
if a.mode == "experts":  # one Kaggle GPU kernel (2 x T4) trains the three LoRA branches; fp16 autocast as in task_sft
    S = lambda g, gpu: f"CUDA_VISIBLE_DEVICES={gpu} python scripts/gpu/task_sft.py --base {a.base} --group {g} --steps {a.steps} --bs {a.bs} --lora {a.lora} --save_adapter {a.extra} --hours 5 --out /kaggle/working/adapter_{g} > /kaggle/working/{g}.log 2>&1; tail -n 12 /kaggle/working/{g}.log"
    write(a.slug, HEAD + f'''sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
p0 = subprocess.Popen({"; ".join(S(g, 0) for g in GS if g != "knowledge") or "true"!r}, shell=True)
p1 = subprocess.Popen({S("knowledge", 1) if "knowledge" in GS else "true"!r}, shell=True)
p0.wait(); p1.wait()
for g in {GS!r}: print("EXPERT_DONE", g, os.path.exists(f"/kaggle/working/adapter_{{g}}/adapter_config.json"), flush=True)
''', [], gpu=True)
elif a.mode == "distill":  # rounds 16-17: KnOTS merge (CPU), then two distillation variants in parallel, one per T4
    D = lambda kind, gpu, extra: f"CUDA_VISIBLE_DEVICES={gpu} python scripts/gpu/distill_merge.py --base {a.base} --student /kaggle/tmp/knots --adapters {{AD}} --steps {a.steps} --bs {a.bs} {extra} --hours 3.5 --out /kaggle/working/adapter_distill_{kind} > /kaggle/working/distill_{kind}.log 2>&1; tail -n 15 /kaggle/working/distill_{kind}.log"
    write(a.slug, HEAD + f'''sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); sys.path.insert(0, ".")
AD = ",".join(os.path.dirname(glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True)[0]) for g in {GROUPS!r})
print("adapters", AD, flush=True)
import torch
from e2d.e2d12b.pipeline import build, METHOD
from transformers import AutoTokenizer
mm = build("{a.base}", AD.split(",")); mm.half().save_pretrained("/kaggle/tmp/knots"); AutoTokenizer.from_pretrained("{a.base}").save_pretrained("/kaggle/tmp/knots"); del mm
print("student built", METHOD, flush=True)
PS = [subprocess.Popen(c, shell=True) for c in [{", ".join("f" + repr(D(k, i, ("--depth " + l) if l else "")) for i, (k, l) in enumerate(v.split(":") for v in a.variants.split(";")))}]]
for q in PS: q.wait()
for k in {[v.split(":")[0] for v in a.variants.split(";")]!r}: print("DISTILL_DONE", k, os.path.exists(f"/kaggle/working/adapter_distill_{{k}}/adapter_config.json"), flush=True)
''', a.src.split(","), gpu=True)
elif a.mode == "mtl":  # multi-task LoRA control: one adapter on all three groups (balanced), same total steps as the branches
    M_ = lambda r, gpu: f"CUDA_VISIBLE_DEVICES={gpu} python scripts/gpu/task_sft.py --base {a.base} --group all --balance_groups --steps {a.steps} --bs {a.bs} --lora {r} --save_adapter --hours 8 --out /kaggle/working/adapter_mtl{r} > /kaggle/working/mtl{r}.log 2>&1; tail -n 12 /kaggle/working/mtl{r}.log"
    RS = a.ranks.split(",")
    write(a.slug, HEAD + f'''sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
PS = [subprocess.Popen(c, shell=True) for c in {[M_(r, i) for i, r in enumerate(RS)]!r}]
for q in PS: q.wait()
for r in {RS!r}: print("MTL_DONE", r, os.path.exists(f"/kaggle/working/adapter_mtl{{r}}/adapter_config.json"), flush=True)
''', [], gpu=True)
elif a.mode == "evalgpu":  # reference models on Kaggle 2 x T4 (too large or too slow for CPU): evaluate.py per model
    groups = [g.split(",") for g in a.models.split(";")]
    safe = lambda mid: mid.split("|")[0].replace("/", "__")
    cmd = lambda mid, cuda: (f"CUDA_VISIBLE_DEVICES={cuda} python scripts/gpu/evaluate.py {mid.split('|')[0]} --limit {a.limit} --mmlu_n 500 --tasks {a.tasks} "
                             f"{mid.split('|')[1] if '|' in mid else ''} --out /kaggle/working/{safe(mid)}.eval.json > /kaggle/working/{safe(mid)}.log 2>&1; tail -n 3 /kaggle/working/{safe(mid)}.log")
    jobs = ["; ".join(cmd(mid, "0,1" if len(groups) == 1 else str(i)) for mid in g) for i, g in enumerate(groups)]
    names = [safe(mid) for g in groups for mid in g]
    write(a.slug, HEAD + f'''sh("pip install -q -U bitsandbytes accelerate || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
PS = [subprocess.Popen(c, shell=True) for c in {jobs!r}]
for q in PS: q.wait()
for n in {names!r}:
    try: print("RESJSON", n, json.dumps(json.load(open(f"/kaggle/working/{{n}}.eval.json"))), flush=True)
    except Exception as ex: print("NORES", n, ex, flush=True)
print("EVALGPU_DONE", flush=True)
''', [], gpu=True)
elif a.mode == "audit":  # exclusive-knowledge audit (scripts/gpu/exclusive_audit.py), Kaggle CPU
    write(a.slug, HEAD + f'''sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
AD = ",".join(os.path.dirname(glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True)[0]) for g in {GROUPS!r})
sh(f"python scripts/gpu/exclusive_audit.py --base {a.base} --adapters {{AD}} --models {a.models} --n {a.limit} --out /kaggle/working/audit.json 2>&1 | grep -v -i warning | tail -n 15")
print("AUDIT_DONE", flush=True)
''', a.src.split(","))
elif a.mode == "true":  # E2D on tiny pretrained models (e2d/e2dtrue): merge + optional healing + ten-task score, Kaggle GPU
    files = {os.path.relpath(f, R): base64.b64encode(open(f, "rb").read()).decode() for f in sorted(glob.glob(os.path.join(R, "e2d/e2dtrue/*.py")))}
    if a.recipe: files["e2d/e2dtrue/recipe.py"] = base64.b64encode(open(a.recipe, "rb").read()).decode()
    write(f"e2d12b-t-{a.hash}", HEAD + f'''FILES = {files!r}
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
for rel, b in FILES.items(): os.makedirs(os.path.dirname(rel), exist_ok=True); open(rel, "wb").write(base64.b64decode(b))
sh("python -u -m e2d.e2dtrue.run --out /kaggle/working 2>&1 | grep --line-buffered -v -i warning")
print("TRUE_DONE", flush=True)
''', [], gpu=not a.cpu)
elif a.mode == "experts_cpu":
    for g in GROUPS:
        write(f"e2d12b-x-{g}", HEAD + f'''sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
sh("python scripts/gpu/task_sft.py --base {a.base} --group {g} --steps {a.steps} --bs 4 --device cpu --lora 16 --save_adapter --hours 8 --out /kaggle/working/adapter_{g} 2>&1 | grep -v -i warning | tail -n 6")
print("EXPERT_DONE", "{g}", os.path.exists("/kaggle/working/adapter_{g}/adapter_config.json"))
''', [])
else:
    files = {os.path.relpath(f, R): base64.b64encode(open(f, "rb").read()).decode() for f in sorted(glob.glob(os.path.join(R, "e2d/e2d12b/*.py")))}
    if a.kind in ("full", "fullbase"):  # full protocol: six tasks, visible (0-499) and hidden (500-999), Kaggle CPU
        slug = f"e2d12b-f-{a.hash}"
        T = a.tasks
        code = HEAD + f'''FILES = {files!r}
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d")
for rel, b in FILES.items(): open(rel, "wb").write(base64.b64decode(b))
M = "{a.base}"
if "{a.kind}" == "full":
    ad = [(lambda h: os.path.dirname(h[0]) if h else "none")(glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True)) for g in {GROUPS!r}]
    sys.path.insert(0, "."); import torch
    from e2d.e2d12b.pipeline import build
    from transformers import AutoTokenizer
    m = build(M, ad); m.save_pretrained("/kaggle/working/merged"); AutoTokenizer.from_pretrained(M).save_pretrained("/kaggle/working/merged"); del m
    M = "/kaggle/working/merged"
if "{a.script}" == "gen_eval.py": sh("pip install -q --no-deps lm_eval==0.4.13 && pip install -q langdetect immutabledict nltk sacrebleu sqlitedict || true")  # --no-deps: lm_eval's pins downgrade huggingface-hub below transformers 5
for sp, ev in [x for x in (("visible", "--limit {a.limit} --mmlu_n 500"), ("hidden", "--offset {a.limit} --limit {a.limit} --mmlu_n 500")) if x[0] in {a.splits.split(",")!r}]:
    sh(f"python scripts/gpu/{a.script} {{M}} {{ev}} --tasks {T} --out /kaggle/working/{{sp}}.eval.json 2>&1 | grep -v -i warning | tail -n 4")
    try: print("RESJSON", sp, json.dumps(json.load(open(f"/kaggle/working/{{sp}}.eval.json"))), flush=True)
    except Exception as ex: print("NORES", sp, ex, flush=True)
sh("rm -rf /kaggle/working/merged")
print("FULL_DONE")
'''
        write(slug, code, [] if a.kind == "fullbase" else a.src.split(",")); raise SystemExit
    slug = f"e2d12b-m-{a.hash}"
    code = HEAD + f'''FILES = {files!r}
os.makedirs("/kaggle/tmp/e2d/e2d12b", exist_ok=True); open("/kaggle/tmp/e2d/__init__.py", "w").close()
for rel, b in FILES.items(): open("/kaggle/tmp/" + rel, "wb").write(base64.b64decode(b))
os.chdir("/kaggle/tmp")
ad = []
for g in {GROUPS!r}:
    hits = glob.glob(f"/kaggle/input/**/adapter_{{g}}/adapter_config.json", recursive=True); ad.append(os.path.dirname(hits[0]) if hits else None)
print("adapters", ad, flush=True)
arg = "" if "{a.kind}" == "base" else "--adapters " + ",".join(str(x) for x in ad)   # None when a candidate brings its own adapters
sh(f"python -m e2d.e2d12b.light_eval --base {a.base} {{arg}} --out /kaggle/working/result.json 2>&1 | grep -v -i warning | tail -n 5")
try: print("RESJSON light", open("/kaggle/working/result.json").read().replace("\\n", " "), flush=True)
except Exception as e: print("RESJSON missing", e, flush=True)
print("MEASURE_DONE", flush=True)
'''
    write(slug, code, [] if a.kind == "base" else a.src.split(","))
