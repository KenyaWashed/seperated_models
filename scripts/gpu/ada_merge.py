"""Layer-wise learned task arithmetic (AdaMerging-style; latent-refinement idea from the Theta note): instead of one
lam for every weight, learn lam[layer, expert] (plus one global lam per expert for weights outside the decoder layers)
by minimising the multiple-choice loss on data the experts never trained on:
  boolq_np (BoolQ natural perturbations, train split), arc_val (ARC validation), mmlu_val (MMLU validation/dev),
  plus the last examples of the WinoGrande/HellaSwag train lists (seen by the common expert; flagged in the log).
No extra parameters: the result is one dense model of the base's size. Memory-light gradient for lam: with merged
weights W = base + sum_i lam_i tau_i, dL/dlam_{l,i} = sum_{k in layer l} <dL/dW_k, tau_i,k>, so one ordinary
forward/backward of the merged model gives every lam gradient; W is then updated in place by the lam step.
  python scripts/gpu/ada_merge.py --base LiquidAI/LFM2.5-1.2B-Base --experts R,K,C --steps 60 --out DIR"""
import argparse, json, os, re, sys, time, random
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.task_data import load, as_pairs
p = argparse.ArgumentParser(); p.add_argument("--base", required=True); p.add_argument("--experts", required=True)
p.add_argument("--init", type=float, default=0.5); p.add_argument("--steps", type=int, default=60); p.add_argument("--bs", type=int, default=6)
p.add_argument("--lr", type=float, default=0.02); p.add_argument("--n_per", type=int, default=200); p.add_argument("--ctx", type=int, default=384)
p.add_argument("--learn", default="", help="comma list of expert indices whose lam is learned (default: all); others stay at --init")
p.add_argument("--data", default="boolq_np,arc_val,mmlu_val,winogrande,hellaswag"); p.add_argument("--weights", default="", help="per-dataset repeat counts, e.g. 3,1,1")
p.add_argument("--out", required=True); p.add_argument("--device", default="cpu"); p.add_argument("--hours", type=float, default=3.0)
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
t0 = time.time(); dev = a.device; tok = AutoTokenizer.from_pretrained(a.base)
m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32); sd = m.state_dict()
paths = a.experts.split(","); N = len(paths); L = m.config.num_hidden_layers
lay = lambda k: (int(re.search(r"\.layers\.(\d+)\.", k).group(1)) if re.search(r"\.layers\.(\d+)\.", k) else L)  # L = "outside the layers"
TAU = [{} for _ in range(N)]
for i, pth in enumerate(paths):
    esd = AutoModelForCausalLM.from_pretrained(pth, dtype=torch.float32).state_dict()
    for k, v in sd.items():
        if v.dtype.is_floating_point: TAU[i][k] = (esd[k] - v).to(torch.bfloat16)
    del esd; print("loaded expert", i, int(time.time() - t0), "s", flush=True)
lam = torch.full((L + 1, N), a.init)
with torch.no_grad():  # W = base + init * sum tau
    for n_, q in m.named_parameters():
        q.add_(sum(lam[lay(n_), i] * TAU[i][n_].float() for i in range(N)))
m.to(dev); m.config.use_cache = False; m.train()
for q in m.parameters(): q.requires_grad_(True)
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
data = []
WTS = [int(x) for x in a.weights.split(",")] if a.weights else None
for di, name in enumerate(a.data.split(",")):
    try: D = load(name); D = D[-a.n_per:]; data += [(name, ex) for ex in D] * (WTS[di] if WTS else 1); print("data", name, len(D), flush=True)
    except Exception as ex: print("SKIP", name, repr(ex)[:120], flush=True)
random.Random(0).shuffle(data)

def scores(pairs):
    seqs, spans = [], []
    for c, e in pairs:
        ci = tok(c)["input_ids"][-a.ctx:]; ei = tok(e, add_special_tokens=False)["input_ids"][:64]; seqs.append(ci + ei); spans.append((len(ci), len(ei)))
    Lm = max(map(len, seqs)); x = torch.full((len(seqs), Lm), PAD, dtype=torch.long); am = torch.zeros_like(x)
    for j, s_ in enumerate(seqs): x[j, :len(s_)] = torch.tensor(s_); am[j, :len(s_)] = 1
    h = m.model(input_ids=x.to(dev), attention_mask=am.to(dev)).last_hidden_state; out = []
    for j, (lc, le) in enumerate(spans):
        pos = torch.arange(lc - 1, lc + le - 1, device=dev); tgt = x[j, lc:lc + le].to(dev)
        out.append(F.log_softmax(m.lm_head(h[j, pos]).float(), -1).gather(-1, tgt[:, None]).sum())
    return torch.stack(out)

opt_m, opt_v, b1, b2, log = torch.zeros_like(lam), torch.zeros_like(lam), 0.9, 0.99, []
for step in range(a.steps):
    batch = [data[(step * a.bs + j) % len(data)] for j in range(a.bs)]; loss_v, acc = 0.0, 0.0
    m.zero_grad(set_to_none=True)
    for name, ex in batch:
        pairs, gold = as_pairs(ex); s_ = scores(pairs)
        l = F.cross_entropy(s_[None], torch.tensor([gold], device=dev)) / a.bs; l.backward(); loss_v += l.item(); acc += float(s_.argmax().item() == gold) / a.bs
    g = torch.zeros_like(lam)
    with torch.no_grad():
        for n_, q in m.named_parameters():
            if q.grad is None: continue
            gq = q.grad.float(); li = lay(n_)
            for i in range(N): g[li, i] += (gq * TAU[i][n_].float()).sum()
        opt_m.mul_(b1).add_((1 - b1) * g); opt_v.mul_(b2).add_((1 - b2) * g * g)
        step_ = a.lr * (opt_m / (1 - b1 ** (step + 1))) / ((opt_v / (1 - b2 ** (step + 1))).sqrt() + 1e-8)
        if a.learn: step_[:, [i for i in range(N) if str(i) not in a.learn.split(",")]] = 0
        new = (lam - step_).clamp(0.0, 1.5); d = new - lam; lam = new
        for n_, q in m.named_parameters():
            li = lay(n_); q.add_(sum(d[li, i] * TAU[i][n_].float() for i in range(N) if d[li, i] != 0) if (d[lay(n_)] != 0).any() else 0)
    r = {"step": step + 1, "loss": round(loss_v, 4), "acc": round(acc, 3), "lam_mean": [round(float(x), 3) for x in lam.mean(0)], "sec": int(time.time() - t0)}
    print(json.dumps(r), flush=True); log.append(r)
    if time.time() - t0 > a.hours * 3600: print("time limit", flush=True); break
os.makedirs(a.out, exist_ok=True); m.config.use_cache = True
m.half().save_pretrained(a.out); tok.save_pretrained(a.out)
json.dump({"lam": lam.tolist(), "log": log}, open(os.path.join(a.out, "ada_lam.json"), "w"), indent=1); print("saved", a.out, int(time.time() - t0), "s")
