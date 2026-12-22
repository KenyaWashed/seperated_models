"""Exclusive-knowledge audit of E2D compositions (per-item ΔNLL, after arXiv 2612.30467 "Weight Averaging Silently
Drops Exclusive Knowledge").

Items: the first N training items of each branch's own data stream (task_data.mixture(group, seed=0), the order
task_sft.py trains on, so every item was seen by its branch). Score per item = NLL of the gold option continuation
(summed, the quantity the evaluation ranks) and whether the gold option wins.
Exclusive set E_i of branch i: items of group i that branch i learned (NLL_i < NLL_base - DELTA) and that no other
branch learned (NLL_j > NLL_base - DELTA / 2 for j != i).
Retention of model M on E_i: fraction of items where M keeps at least half of branch i's gain,
NLL_M <= NLL_i + (NLL_base - NLL_i) / 2  (equivalently the thresholded per-item ΔNLL = NLL_M - NLL_i is small);
plus accuracy retention: among E_i items that branch i answers correctly, the fraction M also answers correctly.
  python scripts/gpu/exclusive_audit.py --base LiquidAI/LFM2-1.2B --adapters r,k,c --models name=path.py,... --out a.json
Each --models entry is a pipeline file exposing build(base, adapters) (e.g. .auto/candidates/09_knots.py)."""
import argparse, importlib.util, json, os, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.task_data import group_names, mixture, as_pairs

p = argparse.ArgumentParser(); p.add_argument("--base", default="LiquidAI/LFM2-1.2B"); p.add_argument("--adapters", required=True)
p.add_argument("--models", default="", help="name=pipeline.py,... built with build(base, adapters)")
p.add_argument("--n", type=int, default=150); p.add_argument("--delta", type=float, default=0.5); p.add_argument("--ctx", type=int, default=384)
p.add_argument("--out", required=True)
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(os.cpu_count() or 4)
GROUPS = ["reading", "knowledge", "common"]; AD = a.adapters.split(",")
tok = AutoTokenizer.from_pretrained(a.base); PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
ITEMS = []
for gi, g in enumerate(GROUPS):
    it = mixture(group_names(g), seed=0)
    for _ in range(a.n): t, ex = next(it); ITEMS.append((gi, t, ex))
print("items", len(ITEMS), flush=True)


@torch.inference_mode()
def score(m):
    """per item: (gold NLL, gold option wins)"""
    out = []
    for gi, t, ex in ITEMS:
        pairs, gold = as_pairs(ex); seqs, spans = [], []
        for c, e in pairs:
            ci = tok(c)["input_ids"][-a.ctx:]; ei = tok(e, add_special_tokens=False)["input_ids"][:64]; seqs.append(ci + ei); spans.append((len(ci), len(ei)))
        L = max(map(len, seqs)); x = torch.full((len(seqs), L), PAD, dtype=torch.long); am = torch.zeros_like(x)
        for j, s in enumerate(seqs): x[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
        lg = m(input_ids=x, attention_mask=am).logits.float(); s = []
        for j, (lc, le) in enumerate(spans): s.append(F.log_softmax(lg[j, lc - 1:lc + le - 1], -1).gather(-1, x[j, lc:lc + le, None]).sum().item())
        out.append((-s[gold], int(max(range(len(s)), key=s.__getitem__) == gold)))
    return out


def load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod


R = {}; t0 = time.time()
base_mod = load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".auto", "candidates", "00_ta.py"))
m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).eval(); R["base"] = score(m); del m
print("scored base", int(time.time() - t0), flush=True)
for i, d in enumerate(AD):   # each branch alone: base + tau_i
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).eval(); b = base_mod.load_branch(d); sd = dict(m.named_parameters())
    with torch.no_grad():
        for k in b: sd[k].data.add_(base_mod.tau(b, k))
    R[f"branch_{GROUPS[i]}"] = score(m); del m; print("scored branch", GROUPS[i], int(time.time() - t0), flush=True)
for spec_ in [x for x in a.models.split(",") if x]:
    name, path = spec_.split("=", 1)
    try:
        m = load(path).build(a.base, AD).eval(); R[name] = score(m); del m; print("scored", name, int(time.time() - t0), flush=True)
    except Exception as ex: print("FAILED", name, repr(ex)[:300], flush=True)

summary = {}
nb = [x[0] for x in R["base"]]
for gi, g in enumerate(GROUPS):
    idx = [k for k, it in enumerate(ITEMS) if it[0] == gi]; br = [x[0] for x in R[f"branch_{g}"]]
    others = [[x[0] for x in R[f"branch_{h}"]] for h in GROUPS if h != g]
    learned = [k for k in idx if br[k] < nb[k] - a.delta]
    excl = [k for k in learned if all(o[k] > nb[k] - a.delta / 2 for o in others)]
    acc_items = [k for k in excl if R[f"branch_{g}"][k][1]]
    row = {"items": len(idx), "learned": len(learned), "exclusive": len(excl)}
    for name, sc in R.items():
        nm = [x[0] for x in sc]
        row[name] = {"retained": sum(nm[k] <= br[k] + (nb[k] - br[k]) / 2 for k in excl) / max(1, len(excl)),
                     "retained_learned": sum(nm[k] <= br[k] + (nb[k] - br[k]) / 2 for k in learned) / max(1, len(learned)),
                     "acc_retained": sum(sc[k][1] for k in acc_items) / max(1, len(acc_items)),
                     "mean_dnll_excl": sum(nm[k] - br[k] for k in excl) / max(1, len(excl)),
                     "acc_group": sum(sc[k][1] for k in idx) / len(idx)}
    summary[g] = row
json.dump({"args": vars(a), "summary": summary}, open(a.out, "w"), indent=1)
print("AUDIT", json.dumps(summary), flush=True)
