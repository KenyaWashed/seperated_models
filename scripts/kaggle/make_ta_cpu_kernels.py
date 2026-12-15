"""CPU kernels (GPU quota exhausted): evaluate task-arithmetic merges of the Qwen3-0.6B-Base experts of e2d-sft-q3
(kernel_sources) on the HRM suite. No training, so CPU is enough (~1 h per merge)."""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--src", default="e2d-sft-q3")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); p.add_argument("--limit", type=int, default=500); p.add_argument("--only", default=""); p.add_argument("--base", default="Qwen/Qwen3-0.6B-Base")
a = p.parse_args(); B = a.base; T = "arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag"
# (name, lam, extra members): lam None = evaluate the extra member itself (a plain HF model)
JOBS = {"e2d-q3ta-a": [("ta0.5", 0.5, []), ("ta0.75", 0.75, [])], "e2d-q3ta-b": [("ta1.0", 1.0, []), ("ta_r", [1.0, 0.5, 0.5], [])],
        "e2d-q3ta-c": [("qwen3_0.6b_post", None, ["Qwen/Qwen3-0.6B"]), ("ta0.5_post", 0.5, ["Qwen/Qwen3-0.6B"])],
        "e2d-q3ta-d": [("ta0.4", 0.4, []), ("ta_k", [0.5, 0.3, 0.5], [])],
        # interference-aware merges (recent model-merging literature): TSV-M (orthogonalised task singular vectors), TIES
        "e2d-q3m-a": [("tsv1.0", 1.0, [], {"merge": "tsv"}), ("ties1.0", 1.0, [], {"merge": "ties", "ties_k": 0.2})],
        # MMLU on a random 2000-item sample over all subjects (--limit 500 covers only the first ~4 subjects)
        "e2d-mmlu-s": [(n, l, e, {"_tasks": "mmlu", "_ev": "--limit 0 --mmlu_n 2000"}) for n, l, e in
                       [("ta0.5", 0.5, []), ("hrm", None, ["sapientinc/HRM-Text-1B"]), ("q3base", None, ["Qwen/Qwen3-0.6B-Base"])]],
        # HRM on CPU needs >10 h for 2000 items (timed out): first 500 of the same seed-0 shuffle, paired with ours
        "e2d-mmlu-h": [("hrm_n500", None, ["sapientinc/HRM-Text-1B"], {"_tasks": "mmlu", "_ev": "--limit 0 --mmlu_n 500"})],
        "e2d-mmlu-q": [(n, l, e, {"_tasks": "mmlu", "_ev": f"--limit 0 --mmlu_n {k}"}) for n, l, e, k in
                       [("ta0.5_n500", 0.5, [], 500), ("q3base_n500", None, ["Qwen/Qwen3-0.6B-Base"], 500),
                        ("q3base_n2000", None, ["Qwen/Qwen3-0.6B-Base"], 2000)]],
        # base Qwen3 already ties HRM on random-sample MMLU (55.0 vs 54.4); task vectors cost ~2 points (52.8).
        # Keep parts of the network at the base. Protocol R: --limit 500 for five tasks, MMLU random 500 (seed 0).
        "e2d-q3k-a": [(n, 0.5, [], {"ta_keep": r, "_ev": "--limit 500 --mmlu_n 500"}) for n, r in
                      [("keep_mlp", r"\.mlp\."), ("keep_attn", r"self_attn")]],
        "e2d-q3k-b": [(n, 0.5, [], {"ta_keep": r, "_ev": "--limit 500 --mmlu_n 500"}) for n, r in
                      [("keep_midmlp", r"layers\.([89]|1[0-9])\.mlp\."), ("keep_lowmlp", r"layers\.([0-9]|1[0-3])\.mlp\.")]],
        # keep_mlp (base MLPs) restores MMLU to 55.0 and wins 5/6 under R; BoolQ 78.6 is the blocker. Members are
        # [reading, knowledge, common]: give the reading expert its MLP back and/or a larger lam.
        "e2d-q3k-c": [(n, l, [], {"lam_mlp": lm, "_ev": "--limit 500 --mmlu_n 500"}) for n, l, lm in
                      [("mlp_read05", 0.5, [0.5, 0, 0]), ("attn_r1_keepmlp", [1.0, 0.5, 0.5], [0, 0, 0])]],
        "e2d-q3k-d": [(n, l, [], {"lam_mlp": lm, "_ev": "--limit 500 --mmlu_n 500"}) for n, l, lm in
                      [("attn_r1_mlp_read05", [1.0, 0.5, 0.5], [0.5, 0, 0]), ("attn075_keepmlp", 0.75, [0, 0, 0])]],
        # sparse reading-expert MLP vector (largest-magnitude entries only; Localize-and-Stitch / TALL-mask idea)
        "e2d-q3k-e": [(n, 0.5, [], {"lam_mlp": [1.0, 0, 0], "mlp_density": dn, "_ev": "--limit 500 --mmlu_n 500"}) for n, dn in
                      [("mlp_read_top10", 0.1), ("mlp_read_top30", 0.3)]],
        # HIDDEN split (items 500-999; MMLU items 500-999 of the seed-0 shuffle): confirms visible-split choices
        "e2d-hid-a": [("hrm_hidden", None, ["sapientinc/HRM-Text-1B"], {"_ev": "--offset 500 --limit 500 --mmlu_n 500"})],
        "e2d-hid-b": [("keep_mlp_hidden", 0.5, [], {"ta_keep": r"\.mlp\.", "_ev": "--offset 500 --limit 500 --mmlu_n 500"}),
                      ("q3base_hidden", None, ["Qwen/Qwen3-0.6B-Base"], {"_ev": "--offset 500 --limit 500 --mmlu_n 500"})],
        # e2d-hid-a hit the 12 h limit before HellaSwag: run it alone
        "e2d-hid-c": [("hrm_hidden_hs", None, ["sapientinc/HRM-Text-1B"], {"_tasks": "hellaswag", "_ev": "--offset 500 --limit 500"})],
        # other bases under 1.18B (Qwen3.5-0.8B-Base scored 40.2/67.8/61.2/70.2/52.6/53.6 on GPU, visible R)
        "e2d-lfm-base": [("lfm25_12b_base", None, ["LiquidAI/LFM2.5-1.2B-Base"], {"_ev": "--limit 500 --mmlu_n 500"})],
        "e2d-lfm-hid": [("lfm25_base_hidden", None, ["LiquidAI/LFM2.5-1.2B-Base"], {"_ev": "--offset 500 --limit 500 --mmlu_n 500"})],
        # LFM experts (generate with --src e2d-lfm --base LiquidAI/LFM2.5-1.2B-Base)
        "e2d-lfm-hid2": [("lfm_ta05_hidden", 0.5, [], {"_ev": "--offset 500 --limit 500 --mmlu_n 500"})],
        # public models under ~1.5B on the same protocol (visible split); gated Llama-3.2-1B / gemma-3-1b not included
        "e2d-cmp-a": [(n_, None, [m_], {"_ev": "--limit 500 --mmlu_n 500"}) for n_, m_ in
                      [("lfm25_12b_instruct", "LiquidAI/LFM2.5-1.2B-Instruct"), ("olmo2_1b", "allenai/OLMo-2-0425-1B")]],
        "e2d-cmp-b": [(n_, None, [m_], {"_ev": "--limit 500 --mmlu_n 500"}) for n_, m_ in
                      [("qwen25_15b", "Qwen/Qwen2.5-1.5B"), ("qwen3_06b_post", "Qwen/Qwen3-0.6B")]],
        # LFM2.5 dense ladder (bases) for "how large a dense LFM can composed small LFMs beat"
        "e2d-lfm-sizes": [(n_, None, [m_], {"_ev": "--limit 500 --mmlu_n 500"}) for n_, m_ in
                          [("lfm25_230m_base", "LiquidAI/LFM2.5-230M-Base"), ("lfm25_350m_base", "LiquidAI/LFM2.5-350M-Base")]],
        # small frontier models the user listed (post-trained; published GPQA/IFEval numbers use CoT generation)
        "e2d-front-a": [("lfm25_12b_thinking", None, ["LiquidAI/LFM2.5-1.2B-Thinking"], {"_ev": "--limit 500 --mmlu_n 500"}),
                        ("botpsy_08b", None, ["qvac/BotPsy-0.8B"], {"_ev": "--limit 500 --mmlu_n 500"})],
        "e2d-front-b": [("lfm3_17b", None, ["LiquidAI/LFM3-1.7B"], {"_ev": "--limit 500 --mmlu_n 500 --trust_remote_code"}),
                        ("youtu_2b", None, ["tencent/Youtu-LLM-2B"], {"_ev": "--limit 500 --mmlu_n 500"})]}
import sys
only = set(a.only.split(",")) if a.only else None
for name, jobs in JOBS.items():
    if only and name not in only: continue
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", name); os.makedirs(d, exist_ok=True)
    open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob, torch
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("pip install -q -U 'transformers>=5.24' || true")
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d || true")
os.chdir("/kaggle/tmp_e2d"); W = "/kaggle/working"
P = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/x_reading/config.json", recursive=True)[0])); print("src", P, flush=True)
M = [P + "/x_reading", P + "/x_knowledge", P + "/x_common"]
for t, lam, extra, *kw in {jobs!r}:
    kw = dict(kw[0]) if kw else {{}}; tasks = kw.pop("_tasks", "{T}"); ev = kw.pop("_ev", "--limit {a.limit}")
    if lam is None: target = extra[0]
    else: torch.save(dict(e2d_btx=True, members=M + extra, ta_base="{B}", lam=lam, **kw), f"{{W}}/{{t}}.pt"); target = f"{{W}}/{{t}}.pt"
    sh(f"python scripts/gpu/evaluate.py {{target}} {{ev}} --tasks {{tasks}} --out {{W}}/{{t}}.eval.json")
    try: print("RESJSON", t, json.dumps(json.load(open(f"{{W}}/{{t}}.eval.json"))), flush=True)
    except Exception as ex: print("NORES", t, ex, flush=True)
    if lam is not None: os.remove(f"{{W}}/{{t}}.pt")
print("CPU_STAGE_DONE")
''')
    json.dump({"id": f"{a.user}/{name}", "title": name, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
               "competition_sources": [], "kernel_sources": [f"{a.user}/{a.src}"], "model_sources": []}, open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("wrote", name)
