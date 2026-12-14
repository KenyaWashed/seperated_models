"""Build a routed-task-vector model (e2d/routed.py) from full fine-tune experts of ONE base, and train its router.
CPU is enough (SVDs + one forward per router example). Router data = TRAIN splits only (e2d/task_data.py templates),
so the evaluation splits stay unseen.

  python scripts/gpu/build_routed.py --shared Qwen/Qwen3-0.6B-Base \
      --experts R=/path/x_reading,K=/path/x_knowledge,C=/path/x_common \
      --assign boolq:R,arc:K,obqa:K,sciq:K,winogrande:C,hellaswag:none,mmlu_aux:none \
      --rank 128 --layer 14 --n_per 300 --out /kaggle/working/routed_r128.pt

--assign maps each training task to an expert key or 'none' (= shared model alone). Choose it on the VISIBLE split
(e.g. each expert's standalone visible score per task), then confirm the built model on the HIDDEN split.
--shared_ta: use a task-arithmetic merge of the experts as the shared model instead of the base, e.g.
  --shared_ta "lam=0.5,keep=[.]mlp[.]"  (= keep_mlp); deltas are then theta_e - keep_mlp (Twin-Merging style).
"""
import argparse, json, os, sys, random, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.task_data import load
from e2d.routed import RoutedModel, compress, _targets

p = argparse.ArgumentParser()
p.add_argument("--shared", required=True); p.add_argument("--experts", required=True); p.add_argument("--assign", required=True)
p.add_argument("--shared_ta", default=""); p.add_argument("--rank", type=int, default=128); p.add_argument("--layer", type=int, default=-1)
p.add_argument("--n_per", type=int, default=300); p.add_argument("--n_val", type=int, default=100); p.add_argument("--ctx", type=int, default=512)
p.add_argument("--out", required=True); p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
t0 = time.time(); tok = AutoTokenizer.from_pretrained(a.shared)
keys, paths = zip(*[kv.split("=", 1) for kv in a.experts.split(",")]); keys = list(keys)
shared_btx = None
if a.shared_ta:
    from e2d.hf_btx import build_btx
    kv = dict(x.split("=", 1) for x in a.shared_ta.split(","))
    shared_btx = dict(members=list(paths), ta_base=a.shared, lam=float(kv.get("lam", 0.5)), ta_keep=kv.get("keep"))
    shared = build_btx(shared_btx["members"], ta_base=a.shared, lam=shared_btx["lam"], ta_keep=shared_btx["ta_keep"])
else: shared = AutoModelForCausalLM.from_pretrained(a.shared, dtype=torch.float32)
BASE_NP = sum(q.numel() for q in shared.parameters()); ssd = shared.state_dict(); names = [n for n, _ in _targets(shared)]
factors, energy = [], {}
for k, pth in zip(keys, paths):
    esd = AutoModelForCausalLM.from_pretrained(pth, dtype=torch.float32).state_dict()
    f, e = compress(ssd, esd, names, a.rank); factors.append(f); energy[k] = round(e, 4); del esd
    print(json.dumps({"expert": k, "rank": a.rank, "energy_kept": energy[k], "sec": int(time.time() - t0)}), flush=True)
L = a.layer if a.layer >= 0 else shared.config.num_hidden_layers // 2
PAD = tok.eos_token_id
rm = RoutedModel(shared, [{n: (None if x is None else x.float(), y.float()) for n, (x, y) in f.items()} for f in factors],
                 torch.zeros(len(keys) + 1, shared.config.hidden_size), torch.zeros(len(keys) + 1), L, PAD).to(a.device).eval()

# router data: evaluation-template text (context + first option), labelled by --assign; examples taken from the END of
# each train list so they do not overlap the experts' first-in-order training examples more than necessary
assign = dict(x.split(":") for x in a.assign.split(",")); cls_of = lambda v: len(keys) if v == "none" else keys.index(v)
X, Y, G = [], [], []
for task, v in assign.items():
    D = load(task); D = D[-(a.n_per + a.n_val):]
    for i, (c, conts, g) in enumerate(D):
        text = (c[0] + conts) if isinstance(c, list) else (c + conts[0])
        X.append(tok(text)["input_ids"][-a.ctx:]); Y.append(cls_of(v)); G.append((task, i >= a.n_per))
    print("router task", task, "->", v, len(D), flush=True)
feats = []
for i in range(0, len(X), 8):
    B_ = X[i:i + 8]; Lm = max(map(len, B_)); x = torch.full((len(B_), Lm), PAD, dtype=torch.long)
    for j, s in enumerate(B_): x[j, :len(s)] = torch.tensor(s)
    feats.append(rm.features(x.to(a.device)).cpu())
Fx = torch.cat(feats); Yt = torch.tensor(Y); tr = torch.tensor([not v for _, v in G]); va = ~tr
mu, sd = Fx[tr].mean(0), Fx[tr].std(0) + 1e-4; Z = (Fx - mu) / sd
W = torch.zeros(len(keys) + 1, Z.shape[1], requires_grad=True); b = torch.zeros(len(keys) + 1, requires_grad=True)
opt = torch.optim.LBFGS([W, b], max_iter=200, line_search_fn="strong_wolfe")
def closure():
    opt.zero_grad(); l = F.cross_entropy(Z[tr] @ W.t() + b, Yt[tr]) + 1e-3 * W.pow(2).sum(); l.backward(); return l
opt.step(closure)
with torch.no_grad(): pred = (Z @ W.t() + b).argmax(-1)
acc = {t: round(float((pred[[i for i, g in enumerate(G) if g == (t, True)]] == Yt[[i for i, g in enumerate(G) if g == (t, True)]]).float().mean()), 3) for t in assign}
NP = BASE_NP + sum((0 if x is None else x.numel()) + y.numel() for f in factors for x, y in f.values()) + W.numel() + b.numel()
print(json.dumps({"router_val_acc": acc, "params": NP, "layer": L, "energy": energy}), flush=True)
ck = dict(e2d_routed=True, shared=a.shared, shared_btx=shared_btx, keys=keys, experts=list(paths), assign=assign, rank=a.rank,
          factors=factors, router_w=W.detach(), router_b=b.detach(), mu=mu, sd=sd, layer=L, pad_id=PAD, params=NP,
          router_val_acc=acc, energy=energy)
os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True); torch.save(ck, a.out); print("saved", a.out, int(time.time() - t0), "s")
