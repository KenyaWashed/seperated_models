"""Evaluate an E2D checkpoint OR a HuggingFace model with the SAME code (apples-to-apples vs GPT-2):
  * HellaSwag (val, 10042): acc and acc_norm (byte-length normalised, as lm-eval-harness)
  * LAMBADA (OpenAI version, 5153): last-word accuracy (greedy) and target perplexity
  * WikiText-103 test: token perplexity and bits/byte (sliding window 1024 / stride 512)
  * HRM-Text's multiple-choice suite (0-shot log-likelihood, as lm-eval-harness): ARC-Challenge/Easy (acc, acc_norm),
    WinoGrande (partial scoring), BoolQ, MMLU (letter answer)
  python scripts/gpu/evaluate.py merged/cross.pt          python scripts/gpu/evaluate.py openai-community/gpt2
  --limit N evaluates the first N examples of each task (quick checks).
"""
import argparse, json, math, os, re, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GPT, tokenizer, amp_ctx  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--limit", type=int, default=None)
p.add_argument("--tasks", default="hellaswag,lambada,wikitext,arc_challenge,arc_easy,winogrande,boolq,mmlu"); p.add_argument("--out", default=None)
p.add_argument("--bs", type=int, default=16, help="sequences per forward pass (lower it for large-vocabulary models such as Gemma 4)"); p.add_argument("--load_4bit", action="store_true", help="bitsandbytes NF4 weights (14-30B models on 2 x T4)"); p.add_argument("--device_map", default="", help="'auto': shard a large fp16 model over the visible GPUs")
p.add_argument("--trust_remote_code", action="store_true", help="for models that ship their own modeling code (e.g. LiquidAI/LFM3-1.7B); off by default")
p.add_argument("--offset", type=int, default=0, help="evaluate examples [offset, offset+limit): offset 500 = the HIDDEN split (configs are chosen on 0-499)")
p.add_argument("--mmlu_n", type=int, default=0, help="MMLU: random sample (seed 0) of N test items over all 57 subjects instead of the first --limit (which covers only ~4 subjects)")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; amp, _ = amp_ctx(dev)
CK = torch.load(a.model, map_location="cpu") if a.model.endswith(".pt") else None
HFM = CK is not None and CK.get("e2d_hf", False)  # an E2D merge of pretrained HF models (scripts/gpu/heal_hf.py)
BTX = CK is not None and CK.get("e2d_btx", False)  # a BTX composition of fine-tunes of one base (scripts/gpu/task_sft.py)
ROUTED = CK is not None and CK.get("e2d_routed", False)  # routed task vectors (scripts/gpu/build_routed.py, e2d/routed.py)
if ROUTED:
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from e2d.routed import load_routed
    tok = AutoTokenizer.from_pretrained(CK["shared"])
elif BTX:
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from e2d.hf_btx import build_btx
    tok = AutoTokenizer.from_pretrained(CK["members"][0])
elif CK is not None and not HFM: tok = tokenizer()
else:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(CK["members"][0] if HFM else a.model, trust_remote_code=a.trust_remote_code)  # each HF model is scored with ITS OWN tokenizer
EOT = tok.eos_token_id if tok.eos_token_id is not None else 0
ct = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # continuations: never prepend BOS
ROUTES = []
if ROUTED:
    m = load_routed(CK, torch.float32)
    if dev == "cuda": m = m.half()
    CTX = 2048
    def fwd(x, tt=None):
        lg = m(x); ROUTES.extend(m.last_route.tolist()); return lg
elif BTX:
    m = build_btx(CK["members"], dtype={"bf16": torch.bfloat16, "fp16": torch.float16}.get(CK.get("dtype"), torch.float32), top_k=CK.get("top_k"), soup_mlp=CK.get("soup", False), ta_base=CK.get("ta_base"), lam=CK.get("lam"), merge=CK.get("merge", "ta"), ties_k=CK.get("ties_k", 0.2), ta_keep=CK.get("ta_keep"), lam_mlp=CK.get("lam_mlp"), mlp_density=CK.get("mlp_density"), fishers=CK.get("fishers"), fisher_base=CK.get("fisher_base"), fisher_wb=CK.get("fisher_wb", 1.0), fisher_s=CK.get("fisher_s", 1.0))
    if CK.get("router"): print("router", m.load_state_dict(CK["router"], strict=False).unexpected_keys)
    if dev == "cuda": m = m.half()
    CTX = 2048; fwd = lambda x, tt=None: m(x).logits
elif HFM:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    from e2d.hf_merge import load_merged
    m = load_merged(CK, torch.float16 if dev == "cuda" else torch.float32, dev); CTX = 2048
    fwd = lambda x, tt=None: m(x).logits
elif CK is not None:
    ck = CK; m = GPT(**ck["cfg"]); m.load_state_dict(ck["state"]); CTX = ck["cfg"]["T"]
    fwd = lambda x, tt=None: m(x)
else:
    from transformers import AutoModelForCausalLM
    kw = {}
    if a.load_4bit:
        from transformers import BitsAndBytesConfig
        kw = {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16), "device_map": "auto"}
    elif a.device_map: kw = {"device_map": a.device_map}
    try: m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float16 if dev == "cuda" else torch.float32, trust_remote_code=a.trust_remote_code, **kw)
    except (ValueError, KeyError):  # multimodal checkpoints (e.g. Gemma 4): load the image-text model and score its text path
        from transformers import AutoModelForImageTextToText
        m = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float16 if dev == "cuda" else torch.float32, trust_remote_code=a.trust_remote_code, **kw)
    SHARDED = bool(kw)
    CTX = min(getattr(m.config, "max_position_embeddings", 2048), 2048)
    PREFIX = bool(getattr(m.config, "prefix_lm", False))  # e.g. HRM-Text: the context is a bidirectional prefix
    fwd = lambda x, tt=None: m(x, token_type_ids=tt).logits if (PREFIX and tt is not None) else m(x).logits
m = (m if globals().get("SHARDED") else m.to(dev)).eval(); NP = sum(p.numel() for p in m.parameters())
if ROUTED: NP = CK["params"]  # shared + every expert's factors + router (all stored, one expert active per sequence)
if HFM:  # merged members: count the members' weights (diagonal blocks), the connectors' live blocks, embeddings and head
    NP = sum(p.numel() for n_, p in m.named_parameters() if not n_.endswith(".B")) + sum(b.numel() for n_, b in m.named_buffers() if n_.endswith("Wb")) \
        + sum((mod.B.numel() if mod.bus else int(mod.M.sum()) * mod.dout * mod.r) for mod in m.modules() if hasattr(mod, "M"))


@torch.no_grad()
def cont_logprobs(pairs, bs=None, want_dist=False):
    bs = bs or a.bs
    """pairs of (context_ids, continuation_ids) -> list of (sum logprob, all-greedy-correct);
    want_dist=True: the full next-token log-distribution at the first continuation position instead."""
    out = []
    i = 0
    while i < len(pairs):  # token-budgeted batches: at most ~4096 tokens per forward (151k-vocab logits)
        n_ = bs
        while n_ > 1 and n_ * max(min(len(c) + len(t), CTX + 1) for c, t in pairs[i:i + n_]) > 4096: n_ //= 2
        P = pairs[i:i + n_]; i += n_; seqs = [(c + t)[-(CTX + 1):] for c, t in P]; L = max(map(len, seqs))
        x = torch.full((len(P), L - 1), EOT, dtype=torch.long); tt = torch.zeros_like(x)
        for j, ((c, t), s) in enumerate(zip(P, seqs)): x[j, :len(s) - 1] = torch.tensor(s[:-1]); tt[j, :max(1, len(s) - len(t))] = 1
        with amp: lg = fwd(x.to(dev), tt.to(dev))  # log_softmax only at the continuation positions (big vocabularies OOM otherwise)
        for j, ((c, t), s) in enumerate(zip(P, seqs)):
            n = len(t); pos = torch.arange(len(s) - 1 - n, len(s) - 1); tgt = torch.tensor(t)
            l = F.log_softmax(lg[j, pos.to(lg.device)].float(), -1).cpu()
            out.append(l[0] if want_dist else (l.gather(-1, tgt[:, None]).sum().item(), bool((l.argmax(-1) == tgt).all())))
        del lg
    return out


def hellaswag():
    from datasets import load_dataset
    D = load_dataset("Rowan/hellaswag", split="validation")
    if a.limit: D = D.select(range(min(a.offset, len(D)), min(a.offset + a.limit, len(D))))
    pre = lambda s: re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace("  ", " ")
    pairs, meta = [], []
    for ex in D:
        ctx = pre(ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize())
        for e in ex["endings"]:
            e = " " + pre(e); pairs.append((tok(ctx)["input_ids"], ct(e))); meta.append(len(e.encode()))
    R = cont_logprobs(pairs); acc = accn = 0
    for i, ex in enumerate(D):
        s = [R[4 * i + j][0] for j in range(4)]; sn = [s[j] / meta[4 * i + j] for j in range(4)]; lab = int(ex["label"])
        acc += max(range(4), key=lambda j: s[j]) == lab; accn += max(range(4), key=lambda j: sn[j]) == lab
    return {"hellaswag_acc": acc / len(D), "hellaswag_acc_norm": accn / len(D)}


def lambada():
    from datasets import load_dataset
    D = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    if a.limit: D = D.select(range(min(a.offset, len(D)), min(a.offset + a.limit, len(D))))
    pairs = []
    for ex in D:
        c, w = ex["text"].rsplit(" ", 1); pairs.append((tok(c)["input_ids"], ct(" " + w)))
    R = cont_logprobs(pairs)
    return {"lambada_acc": sum(r[1] for r in R) / len(R), "lambada_ppl": math.exp(-sum(r[0] for r in R) / len(R))}


@torch.no_grad()
def wikitext():
    from datasets import load_dataset
    text = "".join(load_dataset("Salesforce/wikitext", data_files={"test": "wikitext-103-raw-v1/test-*.parquet"}, split="test")["text"])
    if a.limit: text = text[:a.limit * 200]
    ids = torch.tensor([EOT] + tok(text)["input_ids"]); T, st = CTX, CTX // 2; tot, last, n = 0.0, 1, 0
    for s in range(0, len(ids) - 1, st):
        x = ids[s:s + T][None].to(dev)
        with amp: lp = F.log_softmax(fwd(x).float(), -1)[0, :-1].cpu()
        y = ids[s + 1:s + T]; lo = max(last, s + 1) - (s + 1)
        tot -= lp[lo:].gather(-1, y[lo:, None]).sum().item(); n += len(y) - lo; last = s + x.shape[1]
        if s + T >= len(ids): break
    return {"wikitext103_token_ppl": math.exp(tot / n), "wikitext103_bpb": tot / math.log(2) / len(text.encode())}


def mc(items, name, norm=True):
    """items: (context, [continuations], gold). 0-shot log-likelihood multiple choice -> acc (+ byte-normalised acc)."""
    ids = [[ct(e) for e in conts] for _, conts, _ in items]
    if all(len(t) == 1 for q in ids for t in q):  # single-token answers (MMLU letters, yes/no): one forward per question
        R = cont_logprobs([(tok(c)["input_ids"], [q[0][0]]) for (c, _, _), q in zip(items, ids)], want_dist=True); acc = 0
        for (c, conts, g), q, lp in zip(items, ids, R): acc += max(range(len(q)), key=lambda j: lp[q[j][0]]) == g
        return {f"{name}_acc": acc / len(items)}
    pairs, meta = [], []
    for c, conts, _ in items:
        for e in conts: pairs.append((tok(c)["input_ids"], ct(e))); meta.append(len(e.encode()))
    R = cont_logprobs(pairs); k = 0; acc = accn = 0
    for c, conts, g in items:
        s = [R[k + j][0] for j in range(len(conts))]; sn = [s[j] / meta[k + j] for j in range(len(conts))]; k += len(conts)
        acc += max(range(len(s)), key=lambda j: s[j]) == g; accn += max(range(len(s)), key=lambda j: sn[j]) == g
    out = {f"{name}_acc": acc / len(items)}
    if norm: out[f"{name}_acc_norm"] = accn / len(items)
    return out


def _ds(*args, **kw):
    from datasets import load_dataset
    D = load_dataset(*args, **kw)
    return D.select(range(min(a.offset, len(D)), min(a.offset + a.limit, len(D)))) if a.limit else D


def arc(sub):
    D = _ds("allenai/ai2_arc", "ARC-Challenge" if sub == "challenge" else "ARC-Easy", split="test")
    items = [(f"Question: {ex['question']}\nAnswer:", [" " + t for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])) for ex in D]
    return mc(items, f"arc_{sub}")


def winogrande():
    D = _ds("allenai/winogrande", "winogrande_xl", split="validation"); pairs, gold = [], []
    for ex in D:  # partial scoring: P(text after the blank | text before the blank with option filled in)
        i = ex["sentence"].index("_"); after = " " + ex["sentence"][i + 1:].strip()
        for o in (ex["option1"], ex["option2"]): pairs.append((tok(ex["sentence"][:i] + o)["input_ids"], ct(after)))
        gold.append(int(ex["answer"]) - 1)
    R = cont_logprobs(pairs)
    return {"winogrande_acc": sum((R[2 * i][0] < R[2 * i + 1][0]) == bool(g) for i, g in enumerate(gold)) / len(gold)}


def boolq():
    D = _ds("google/boolq", split="validation")
    return mc([(f"{ex['passage']}\nQuestion: {ex['question']}?\nAnswer:", [" no", " yes"], int(ex["answer"])) for ex in D], "boolq", norm=False)


def mmlu():
    if a.mmlu_n:
        from datasets import load_dataset
        D = load_dataset("cais/mmlu", "all", split="test").shuffle(seed=0); D = D.select(range(min(a.offset, len(D)), min(a.offset + a.mmlu_n, len(D))))
    else: D = _ds("cais/mmlu", "all", split="test")
    items = [(f"{ex['question'].strip()}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", ex["choices"])) + "Answer:",
              [" A", " B", " C", " D"], ex["answer"]) for ex in D]
    return mc(items, "mmlu", norm=False)


def _try(fn, name):
    """held-out tasks: a dataset that fails to load is reported, not fatal."""
    try: return fn()
    except Exception as ex: return {f"{name}_error": repr(ex)[:200]}


def race():  # reading comprehension (test). NOTE: RACE train is inside MMLU auxiliary_train (knowledge branch data)
    D = _ds("ehovy/race", "all", split="test")
    return mc([(f"{ex['article']}\nQuestion: {ex['question']}\nAnswer:", [" " + o for o in ex["options"]], "ABCD".index(ex["answer"])) for ex in D], "race")


def csqa():  # CommonsenseQA validation (test has no labels)
    D = _ds("tau/commonsense_qa", split="validation")
    return mc([(f"Question: {ex['question']}\nAnswer:", [" " + t for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"]))
               for ex in D if ex["answerKey"] in ex["choices"]["label"]], "csqa")


def siqa():  # Social IQa validation
    last = None
    for repo in ("lighteval/siqa", "allenai/social_i_qa"):
        try: D = _ds(repo, split="validation"); break
        except Exception as ex: last = ex
    else: raise last
    return mc([(f"{ex['context']}\nQuestion: {ex['question']}\nAnswer:", [" " + ex[k] for k in ("answerA", "answerB", "answerC")], int(ex["label"]) - 1) for ex in D], "siqa")


def qasc():  # QASC validation (8 options)
    D = _ds("allenai/qasc", split="validation")
    return mc([(f"Question: {ex['question']}\nAnswer:", [" " + t for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"]))
               for ex in D if ex["answerKey"] in ex["choices"]["label"]], "qasc")


def piqa():  # PIQA validation; parquet mirrors first (the original repo is script-based)
    last = None
    for repo in ("baber/piqa", "nthngdy/piqa"):
        try: D = _ds(repo, split="validation"); break
        except Exception as ex: last = ex
    else: raise last
    return mc([(f"Question: {ex['goal']}\nAnswer:", [" " + ex["sol1"], " " + ex["sol2"]], int(ex["label"])) for ex in D], "piqa")


def proofwriter():  # ProofWriter (OWA, depth-3 questions), True / False / Unknown, tasksource/proofwriter test
    from datasets import load_dataset
    D = load_dataset("tasksource/proofwriter", split="test").filter(lambda ex: str(ex["QDep"]) == "3" and ex["answer"] in ("True", "False", "Unknown") and "OWA" in ex["id"])
    D = D.shuffle(seed=0).select(range(min(a.offset, len(D)), min(a.offset + (a.limit or len(D)), len(D))))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); from e2d.deduction import prompt, OPTS
    return mc([(prompt(ex["theory"], ex["question"]), OPTS, ["True", "False", "Unknown"].index(ex["answer"])) for ex in D], "proofwriter")


def dedgen():  # program-written deduction, held-out names/attributes and longer chains (depth 6-8)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); from e2d.deduction import make
    return mc(make(a.limit or 500, seed=777 + a.offset, depths=(6, 7, 8), heldout=True), "dedgen")


def mmlu_pro():
    """MMLU-Pro (TIGER-Lab/MMLU-Pro test, up to 10 options), zero-shot log-likelihood of the answer letter, in the MMLU
    template. A random sample (seed 0) covers all 14 categories. The official leaderboard uses 5-shot chain of thought,
    so these numbers compare models under this protocol only."""
    from datasets import load_dataset
    D = load_dataset("TIGER-Lab/MMLU-Pro", split="test").shuffle(seed=0)
    D = D.select(range(min(a.offset, len(D)), min(a.offset + (a.limit or len(D)), len(D))))
    L = "ABCDEFGHIJ"
    items = [(f"{ex['question'].strip()}\n" + "".join(f"{L[i]}. {c}\n" for i, c in enumerate(ex["options"])) + "Answer:",
              [f" {L[i]}" for i in range(len(ex["options"]))], int(ex["answer_index"])) for ex in D]
    return mc(items, "mmlu_pro", norm=False)


res = {"model": a.model, "params": NP}
for t in a.tasks.split(","):
    ROUTES.clear()
    res.update({"hellaswag": hellaswag, "lambada": lambada, "wikitext": wikitext, "arc_challenge": lambda: arc("challenge"),
                "arc_easy": lambda: arc("easy"), "winogrande": winogrande, "boolq": boolq, "mmlu": mmlu,
                "race": lambda: _try(race, "race"), "csqa": lambda: _try(csqa, "csqa"), "siqa": lambda: _try(siqa, "siqa"),
                "qasc": lambda: _try(qasc, "qasc"), "piqa": lambda: _try(piqa, "piqa"),
                "proofwriter": lambda: _try(proofwriter, "proofwriter"), "dedgen": lambda: _try(dedgen, "dedgen"),
                "mmlu_pro": lambda: _try(mmlu_pro, "mmlu_pro")}[t]())
    if ROUTED and ROUTES: res[f"{t}_route"] = {str(k): ROUTES.count(k) for k in sorted(set(ROUTES))}  # -1 = shared only
    print(json.dumps(res), flush=True)
out = a.out or (os.path.splitext(a.model)[0] if a.model.endswith(".pt") else "eval_" + a.model.split("/")[-1]) + ".eval.json"
json.dump(res, open(out, "w"), indent=1); print("saved", out)
