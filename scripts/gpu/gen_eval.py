"""Generation benchmarks for E2D-1.2B and reference small models (greedy decoding, the model's own chat template).
  ifeval : google/IFEval (541 prompts with verifiable instructions), scored with lm-eval-harness's IFEval code:
           prompt-level and instruction-level accuracy, strict and loose (Zhou et al. 2023, arXiv 2311.07911).
  gsm8k  : openai/gsm8k test, zero-shot chain of thought, exact match of the final number.
Same command shape as evaluate.py so the Kaggle full-eval kernels can call either:
  python scripts/gpu/gen_eval.py MODEL --limit N --tasks ifeval,gsm8k --out res.json
CPU friendly: batch size 1 with KV cache (left padding is unsafe for LFM2's short convolutions); --hours stops early and
scores what is done (the result records n)."""
import argparse, json, os, re, sys, time
import torch

p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--limit", type=int, default=None)
p.add_argument("--tasks", default="ifeval,gsm8k"); p.add_argument("--out", default=None)
p.add_argument("--offset", type=int, default=0); p.add_argument("--mmlu_n", type=int, default=0, help="ignored (evaluate.py compatibility)")
p.add_argument("--trust_remote_code", action="store_true"); p.add_argument("--hours", type=float, default=10.0)
p.add_argument("--ifeval_max_new", type=int, default=384); p.add_argument("--gsm8k_max_new", type=int, default=320)
p.add_argument("--gsm8k_n", type=int, default=200)
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
torch.set_num_threads(os.cpu_count() or 4)
dev = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=a.trust_remote_code)
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if dev == "cuda" else torch.float32,
                                         trust_remote_code=a.trust_remote_code).to(dev).eval()
CHAT = bool(getattr(tok, "chat_template", None)); T0 = time.time(); BUDGET = a.hours * 3600


def prompt_ids(text):
    if CHAT:
        s = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=False)
        return tok(s, add_special_tokens=False, return_tensors="pt")["input_ids"]
    return tok(text + "\n", return_tensors="pt")["input_ids"]


@torch.inference_mode()
def generate(text, max_new):
    ids = prompt_ids(text).to(dev)
    out = m.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new, do_sample=False,
                     pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def ifeval():
    from lm_eval.tasks.ifeval import utils as U
    D = load_dataset("google/IFEval", split="train"); D = D.select(range(a.offset, min(len(D), a.offset + (a.limit or len(D)))))
    ps = pl = 0; inst_s, inst_l = [], []; n = 0
    for ex in D:
        if time.time() - T0 > BUDGET: break
        r = U.process_results(ex, [generate(ex["prompt"], a.ifeval_max_new)]); n += 1
        ps += r["prompt_level_strict_acc"]; pl += r["prompt_level_loose_acc"]; inst_s += r["inst_level_strict_acc"]; inst_l += r["inst_level_loose_acc"]
        if n % 25 == 0: print(json.dumps({"ifeval_n": n, "prompt_strict": round(ps / n, 4), "sec": int(time.time() - T0)}), flush=True)
    return {"ifeval_n": n, "ifeval_prompt_strict": ps / max(1, n), "ifeval_prompt_loose": pl / max(1, n),
            "ifeval_inst_strict": sum(inst_s) / max(1, len(inst_s)), "ifeval_inst_loose": sum(inst_l) / max(1, len(inst_l))}


def _num(s):
    s = s.replace(",", "").replace("$", "")
    m_ = re.findall(r"answer is[^0-9\-]*(-?\d+(?:\.\d+)?)", s, flags=re.I) or re.findall(r"-?\d+(?:\.\d+)?", s)
    return float(m_[-1]) if m_ else None


def gsm8k():
    D = load_dataset("openai/gsm8k", "main", split="test"); D = D.select(range(min(len(D), a.gsm8k_n)))
    ok = n = 0
    for ex in D:
        if time.time() - T0 > BUDGET: break
        q = ex["question"] + "\nSolve the problem step by step, then finish with \"The answer is <number>.\""
        pred = _num(generate(q, a.gsm8k_max_new)); gold = float(ex["answer"].split("####")[-1].strip().replace(",", ""))
        ok += int(pred is not None and abs(pred - gold) < 1e-6); n += 1
        if n % 25 == 0: print(json.dumps({"gsm8k_n": n, "acc": round(ok / n, 4), "sec": int(time.time() - T0)}), flush=True)
    return {"gsm8k_n": n, "gsm8k_acc": ok / max(1, n)}


res = {"model": a.model, "params": sum(q.numel() for q in m.parameters()), "chat_template": CHAT}
for t in a.tasks.split(","):
    try: res.update({"ifeval": ifeval, "gsm8k": gsm8k}[t]())
    except Exception as ex: res[f"{t}_error"] = repr(ex)[:300]
    print(json.dumps(res), flush=True)
json.dump(res, open(a.out or "gen_eval.json", "w"), indent=1); print("saved", a.out)
