"""Fixed light benchmark for the E2D-1.2B autoresearch session (see .auto/benchmark.md). Never change it mid-session.

Tasks and item pools (zero-shot log-likelihood ranking, the templates of scripts/gpu/evaluate.py):
  boolq       google/boolq validation, items 2000-3269 (outside every split used so far)
  arc_easy    allenai/ai2_arc ARC-Easy VALIDATION split (the log evaluates ARC on test)
  winogrande  winogrande_xl validation, items 1000-1266, partial scoring
A seed s draws N items per task from each pool with random.Random(s). Score of a seed = mean accuracy over the three
tasks; reported: mean and standard deviation over seeds 0, 1, 2, and the wall time.
  python -m e2d.e2d12b.light_eval --base LiquidAI/LFM2-1.2B [--adapters a,b,c] --out res.json"""
import argparse, json, os, random, statistics, sys, time
import torch, torch.nn.functional as F

N_PER, SEEDS = 100, (0, 1, 2)


def pools():
    from datasets import load_dataset
    bq = load_dataset("google/boolq", split="validation")
    boolq = [(f"{e['passage']}\nQuestion: {e['question']}?\nAnswer:", [" no", " yes"], int(e["answer"])) for e in bq.select(range(2000, len(bq)))]
    ae = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
    arc = [(f"Question: {e['question']}\nAnswer:", [" " + t for t in e["choices"]["text"]], e["choices"]["label"].index(e["answerKey"]))
           for e in ae if e["answerKey"] in e["choices"]["label"]]
    wg = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
    wino = []
    for e in wg.select(range(1000, len(wg))):
        i = e["sentence"].index("_"); after = " " + e["sentence"][i + 1:].strip()
        wino.append(("WG", [e["sentence"][:i] + o for o in (e["option1"], e["option2"])], after, int(e["answer"]) - 1))
    return {"boolq": boolq, "arc_easy": arc, "winogrande": wino}


def pick(pool, seed):
    return sorted(random.Random(seed).sample(range(len(pool)), min(N_PER, len(pool))))


@torch.inference_mode()
def seq_logprob(m, tok, ctxs, conts):
    """sum log p(cont | ctx) for each pair; one padded batch."""
    seqs, spans = [], []
    for c, e in zip(ctxs, conts):
        ci = tok(c)["input_ids"][-1024:]; ei = tok(e, add_special_tokens=False)["input_ids"][:64]
        seqs.append(ci + ei); spans.append((len(ci), len(ei)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    L = max(map(len, seqs)); x = torch.full((len(seqs), L), pad, dtype=torch.long); am = torch.zeros_like(x)
    for j, s in enumerate(seqs): x[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
    lg = m(input_ids=x, attention_mask=am).logits.float()
    out = []
    for j, (lc, le) in enumerate(spans):
        lp = F.log_softmax(lg[j, lc - 1:lc + le - 1], -1); out.append(lp.gather(-1, x[j, lc:lc + le, None]).sum().item())
    return out


def correct(m, tok, task, ex):
    if task == "winogrande":
        _, ctxs, after, gold = ex; s = seq_logprob(m, tok, ctxs, [after, after])
    else:
        ctx, opts, gold = ex; s = seq_logprob(m, tok, [ctx] * len(opts), opts)
    return int(max(range(len(s)), key=s.__getitem__) == gold)


def run(m, tok):
    P = pools(); cache, per_seed = {}, {}
    for s in SEEDS:
        accs = {}
        for t, pool in P.items():
            idx = pick(pool, s)
            for i in idx:
                if (t, i) not in cache: cache[(t, i)] = correct(m, tok, t, pool[i])
            accs[t] = sum(cache[(t, i)] for i in idx) / len(idx)
        per_seed[s] = accs
    means = [sum(a.values()) / len(a) for a in per_seed.values()]
    return per_seed, statistics.mean(means), statistics.stdev(means), len(cache)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--base", default="LiquidAI/LFM2-1.2B"); p.add_argument("--adapters", default="")
    p.add_argument("--out", required=True); a = p.parse_args()
    t0 = time.time(); torch.set_num_threads(os.cpu_count() or 4)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base)
    if a.adapters:
        from e2d.e2d12b.pipeline import build
        m = build(a.base, a.adapters.split(","))
    else:
        m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).eval()
    per_seed, mu, sd, n = run(m, tok); dt = time.time() - t0
    json.dump({"per_seed": per_seed, "score": mu, "std": sd, "time_s": dt, "items": n}, open(a.out, "w"), indent=1)
    print(f"RESULT score={mu:.4f} std={sd:.4f} time_s={dt:.0f}", flush=True)
