"""Evaluate an E2D checkpoint OR a HuggingFace model with the SAME code (apples-to-apples vs GPT-2):
  * HellaSwag (val, 10042): acc and acc_norm (byte-length normalised, as lm-eval-harness)
  * LAMBADA (OpenAI version, 5153): last-word accuracy (greedy) and target perplexity
  * WikiText-103 test: token perplexity and bits/byte (sliding window 1024 / stride 512)
  python scripts/gpu/evaluate.py merged/cross.pt          python scripts/gpu/evaluate.py openai-community/gpt2
  --limit N evaluates the first N examples of each task (quick checks).
"""
import argparse, json, math, os, re, sys
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GPT, tokenizer, amp_ctx  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("model"); p.add_argument("--limit", type=int, default=None)
p.add_argument("--tasks", default="hellaswag,lambada,wikitext"); p.add_argument("--out", default=None)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"; amp, _ = amp_ctx(dev); tok = tokenizer(); EOT = tok.eos_token_id
if a.model.endswith(".pt"):
    ck = torch.load(a.model, map_location="cpu"); m = GPT(**ck["cfg"]); m.load_state_dict(ck["state"]); CTX = ck["cfg"]["T"]
    fwd = lambda x: m(x)
else:
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(a.model); CTX = m.config.max_position_embeddings
    fwd = lambda x: m(x).logits
m = m.to(dev).eval(); NP = sum(p.numel() for p in m.parameters())


@torch.no_grad()
def cont_logprobs(pairs, bs=16):
    """pairs of (context_ids, continuation_ids) -> list of (sum logprob, all-greedy-correct)."""
    out = []
    for i in range(0, len(pairs), bs):
        P = pairs[i:i + bs]; seqs = [(c + t)[-(CTX + 1):] for c, t in P]; L = max(map(len, seqs))
        x = torch.full((len(P), L - 1), EOT, dtype=torch.long)
        for j, s in enumerate(seqs): x[j, :len(s) - 1] = torch.tensor(s[:-1])
        with amp: lp = F.log_softmax(fwd(x.to(dev)).float(), -1).cpu()
        for j, ((c, t), s) in enumerate(zip(P, seqs)):
            n = len(t); pos = torch.arange(len(s) - 1 - n, len(s) - 1); tgt = torch.tensor(t)
            l = lp[j, pos]; out.append((l.gather(-1, tgt[:, None]).sum().item(), bool((l.argmax(-1) == tgt).all())))
    return out


def hellaswag():
    from datasets import load_dataset
    D = load_dataset("Rowan/hellaswag", split="validation")
    if a.limit: D = D.select(range(a.limit))
    pre = lambda s: re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace("  ", " ")
    pairs, meta = [], []
    for ex in D:
        ctx = pre(ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize())
        for e in ex["endings"]:
            e = " " + pre(e); pairs.append((tok(ctx)["input_ids"], tok(e)["input_ids"])); meta.append(len(e.encode()))
    R = cont_logprobs(pairs); acc = accn = 0
    for i, ex in enumerate(D):
        s = [R[4 * i + j][0] for j in range(4)]; sn = [s[j] / meta[4 * i + j] for j in range(4)]; lab = int(ex["label"])
        acc += max(range(4), key=lambda j: s[j]) == lab; accn += max(range(4), key=lambda j: sn[j]) == lab
    return {"hellaswag_acc": acc / len(D), "hellaswag_acc_norm": accn / len(D)}


def lambada():
    from datasets import load_dataset
    D = load_dataset("EleutherAI/lambada_openai", "default", split="test")
    if a.limit: D = D.select(range(a.limit))
    pairs = []
    for ex in D:
        c, w = ex["text"].rsplit(" ", 1); pairs.append((tok(c)["input_ids"], tok(" " + w)["input_ids"]))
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


res = {"model": a.model, "params": NP}
for t in a.tasks.split(","):
    res.update({"hellaswag": hellaswag, "lambada": lambada, "wikitext": wikitext}[t]()); print(json.dumps(res), flush=True)
out = a.out or (os.path.splitext(a.model)[0] if a.model.endswith(".pt") else "eval_" + a.model.split("/")[-1]) + ".eval.json"
json.dump(res, open(out, "w"), indent=1); print("saved", out)
