"""Measure a HuggingFace causal LM (e.g. GPT-2) on the SAME files/metrics as benchmarks/evaluate.py:
test bits/byte (tokenizer-independent), word ppl (same token count), BLiMP accuracy (raw sentences).
Usage: python benchmarks/eval_hf.py openai-community/gpt2 data_ptb ptb"""
import sys, os, json, math
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
name, ddir, style = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name).eval()
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
T, stride = 1024, 512

@torch.no_grad()
def test_bits():
    text = open(f"{ddir}/test.txt", encoding="utf8").read(); nbytes = len(text.encode())
    ids = [bos] + tok(text)["input_ids"]; ids = torch.tensor(ids); tot, last = 0.0, 1
    for s in range(0, len(ids) - 1, stride):
        x = ids[s:s + T][None]; lp = F.log_softmax(m(x).logits.float(), -1)[0, :-1]
        y = ids[s + 1:s + T]; nll = -lp.gather(-1, y[:, None])[:, 0]
        lo = max(last, s + 1) - (s + 1); tot += nll[lo:].sum().item(); last = s + x.shape[1]
        if s + T >= len(ids): break
    return tot / math.log(2), nbytes

@torch.no_grad()
def seq_lp(sents, bs=64):
    out = []
    for i in range(0, len(sents), bs):
        B = [[bos] + tok(s)["input_ids"] for s in sents[i:i + bs]]; L = max(map(len, B))
        x = torch.full((len(B), L), bos); msk = torch.zeros(len(B), L - 1)
        for j, b in enumerate(B): x[j, :len(b)] = torch.tensor(b); msk[j, :len(b) - 1] = 1
        lp = F.log_softmax(m(x[:, :-1]).logits.float(), -1).gather(-1, x[:, 1:, None])[..., 0]
        out += (lp * msk).sum(1).tolist()
    return out

bits, nb = test_bits(); ntok = sum(len(l.split()) + 1 for l in open(f"{ddir}/test.txt", encoding="utf8"))
res = {"model": name, "params": sum(p.numel() for p in m.parameters()), "test_bpb": bits / nb, "word_ppl": 2 ** (bits / ntok)}
print(f"{name} {ddir}: bpb {bits/nb:.4f} word-ppl {2**(bits/ntok):.2f}", flush=True)
if os.environ.get("BLIMP", "1") == "1":
    acc = {}
    for p in json.load(open("benchmarks/blimp_paradigms.json")):
        R = [json.loads(l) for l in open(f"data_blimp/{p}.jsonl")]
        g = seq_lp([r["sentence_good"] for r in R]); b = seq_lp([r["sentence_bad"] for r in R])
        acc[p] = float(np.mean([x > y for x, y in zip(g, b)]))
    res["blimp"] = float(np.mean(list(acc.values()))); res["blimp_by_paradigm"] = acc
    print(f"BLiMP {100*res['blimp']:.1f}", flush=True)
os.makedirs("results/hf", exist_ok=True)
json.dump(res, open(f"results/hf/{name.split('/')[-1]}_{os.path.basename(ddir)}.json", "w"), indent=1)
