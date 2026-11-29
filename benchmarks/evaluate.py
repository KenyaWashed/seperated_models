"""Benchmark evaluation of saved E2D / dense / small models.
  * test bits/byte on the official test split (sliding window, stride T/2)
  * word-level perplexity = 2^(total bits / #word tokens incl. <eos>)   (standard PTB/WT2 token count)
  * BLiMP zero-shot accuracy (P(good) > P(bad), full-sentence method of Warstadt et al. 2020)
Usage: python benchmarks/evaluate.py results/b_ptb data_ptb ptb"""
import sys, os, json, re, math, glob
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from e2d import GPT
torch.set_num_threads(4)
run, ddir, style = sys.argv[1], sys.argv[2], sys.argv[3]

def load(p):
    ck = torch.load(p)
    if "cfg" in ck: m = GPT(**ck["cfg"]); m.load_state_dict(ck["state"])
    else:
        L = 1 + max(int(k.split(".")[1]) for k in ck if k.startswith("blocks."))
        m = GPT(d=ck["emb.weight"].shape[1], L=L, h=int(os.environ.get("E2D_H", 2)), T=ck["pos"].shape[0]); m.load_state_dict(ck)
    return m.eval()

smalls = [load(p) for p in sorted(glob.glob(f"{run}/small*.pt"))]
models = {"small (avg of K)": smalls, "ensemble": "ens"}
for p in sorted(glob.glob(f"{run}/*.pt")):
    n = os.path.basename(p)[:-3]
    if n.startswith(("heal", "dense")): models[n] = load(p)

@torch.no_grad()
def lp_fn(name, m, x):
    if m == "ens":  # logit ensemble = what E2D equals at init
        return F.log_softmax(torch.stack([s(x) for s in smalls]).mean(0), -1)
    return F.log_softmax(m(x), -1)

@torch.no_grad()
def test_bits(name, m, T=128, bs=64):
    a = torch.from_numpy(np.fromfile(f"{ddir}/test.bin", np.uint8).astype(np.int64))
    stride = T // 2; starts = list(range(0, len(a) - 1 - T, stride)) + [len(a) - 1 - T]
    tot, cnt, last = 0.0, 0, 0
    for i in range(0, len(starts), bs):
        S = starts[i:i + bs]
        x = torch.stack([a[s:s + T] for s in S]); y = torch.stack([a[s + 1:s + 1 + T] for s in S])
        nll = -lp_fn(name, m, x).gather(-1, y[..., None])[..., 0]
        for j, s in enumerate(S):  # score only targets not yet scored
            lo = max(last, s + 1) - (s + 1); tot += nll[j, lo:].sum().item(); cnt += T - lo; last = s + 1 + T
    assert cnt == len(a) - 1, (cnt, len(a))
    return tot / math.log(2), cnt

def blimp_fmt(s):
    s = s.strip()
    s = re.sub(r"n't\b", " n't", s); s = re.sub(r"'(s|re|ve|ll|d|m)\b", r" '\1", s)
    if style == "ptb":
        s = re.sub(r"[.,!?;:\"]", "", s.lower()); s = re.sub(r"\d+", "N", s)
        return " " + " ".join(s.split()) + " \n"
    s = re.sub(r"([.,!?;:])", r" \1", s); return " " + " ".join(s.split()) + " \n"

@torch.no_grad()
def seq_lp(name, m, sents, bs=256):
    out = []
    for i in range(0, len(sents), bs):
        B = [b"\n" + s.encode()[:126] for s in sents[i:i + bs]]; L = max(map(len, B))
        x = torch.zeros(len(B), L, dtype=torch.long); msk = torch.zeros(len(B), L - 1)
        for j, b in enumerate(B): x[j, :len(b)] = torch.tensor(list(b)); msk[j, :len(b) - 1] = 1
        lp = lp_fn(name, m, x[:, :-1]).gather(-1, x[:, 1:, None])[..., 0]
        out += (lp * msk).sum(1).tolist()
    return out

def blimp(name, m):
    names = json.load(open("benchmarks/blimp_paradigms.json"))[:int(os.environ.get("BLIMP_N", 999))]; acc = {}
    for p in names:
        R = [json.loads(l) for l in open(f"data_blimp/{p}.jsonl")]
        g = seq_lp(name, m, [blimp_fmt(r["sentence_good"]) for r in R]); b = seq_lp(name, m, [blimp_fmt(r["sentence_bad"]) for r in R])
        acc[p] = float(np.mean([x > y for x, y in zip(g, b)]))
    return acc

ntok = sum(len(l.split()) + 1 for l in open(f"{ddir}/test.txt", encoding="utf8"))
res = {"n_word_tokens": ntok}
for name, m in models.items():
    if isinstance(m, list):  # report mean of individual small models
        rs = [test_bits(name, s) for s in m]; bits = float(np.mean([r[0] for r in rs])); nb = rs[0][1]
        bl = None; np_ = m[0].nparams()
        accs = [blimp(name, s) for s in m]; bl = {k: float(np.mean([a[k] for a in accs])) for k in accs[0]}
    else:
        bits, nb = test_bits(name, m); bl = blimp(name, m)
        np_ = sum(s.nparams() for s in smalls) if m == "ens" else m.nparams()
    res[name] = {"params": np_, "test_bpb": bits / nb, "word_ppl": 2 ** (bits / ntok), "blimp": float(np.mean(list(bl.values()))), "blimp_by_paradigm": bl}
    print(f"{name:22s} params {np_/1e6:6.2f}M  test bpb {bits/nb:.4f}  word-ppl {2**(bits/ntok):8.2f}  BLiMP {res[name]['blimp']*100:.1f}%", flush=True)
json.dump(res, open(f"{run}/bench.json", "w"), indent=1)
