"""Toy test: which kind of healing can beat the best single member once members are SATURATED (pretrained regime)?

Setup that mirrors Session 4 (Qwen2.5-0.5B Base + Instruct, eval on zero-shot tasks, healing on web text):
  - "web" pretraining mix = python 40% + cpp 40% + prose 20% (byte level)
  - Base B  : GPT d=128 L=4 trained PRE steps on the mix
  - Instr I : B fully fine-tuned 400 steps on prose (the "task format"); I is the best single member on prose
  - Teacher : dense GPT d=256 L=4 trained TPRE (default 3000) steps on the mix, then the same 400-step prose fine-tune (analog of a
              stronger same-family instruct model, e.g. Qwen2.5-1.5B/3B-Instruct)
  - "task"  = prose test bpb (analog of the zero-shot task suite); "web" = mean bpb over the three domains
  - Merge   = exact width merge (K=2, width 256), logits = mean of members at init
Healing variants (members frozen in every arm except the controls), all with H steps, batch 32 x 128 bytes:
  merge        : no training (the plain merge)
  conn_web     : all-to-all off-diagonal connectors, CE on the web mix          (= what Session 4 did)
  conn_task    : connectors, CE on prose train (task-format data, not the test files)
  conn_kd_web  : connectors, KL to the teacher on the web mix                   (strong-teacher healing)
  gate_task    : only a per-token gate over member logits (hidden -> K weights, zero init = plain merge), CE on prose
  gate_kd_web  : gate only, KL to the teacher on the web mix
  ctl_ft_task  : control, fine-tune I alone on prose with the same steps (no composition)
  ctl_kd_web   : control, KD from the teacher into I alone on the web mix
  conn_kd_task / gate_kd_task / ctl_kd_task : the same three, KL to the teacher on prose train (task-format data)
  (ARMS=a,b runs only those arms; results are merged into the existing json)
Usage: python heal_toy.py SEED PRE H   (writes results/heal_s{SEED}_pre{PRE}.json)"""
import sys, os, math, time, json, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from e2d_model import GPT
torch.set_num_threads(int(os.environ.get("TH", 4)))
DATA = os.environ.get("DATA", "/home/user/heal/data"); CK = os.environ.get("CK", "/home/user/heal/ck")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DOM = ["python", "cpp", "prose"]; MIX = [0.4, 0.4, 0.2]; T = 128; BS = 32; d = 128; L = 4; h = 4
SEED, PRE, H = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); TPRE = int(os.environ.get("TPRE", 3000))
A = {s: {k: np.fromfile(f"{DATA}/{k}.{s}.bin", dtype=np.uint8) for k in DOM} for s in ("train", "test")}

def batch(rng, doms, probs, split="train"):
    ks = rng.choice(len(doms), BS, p=probs); xs = []
    for k in ks:
        a = A[split][doms[k]]; j = rng.integers(0, len(a) - T - 1); xs.append(a[j:j + T + 1])
    w = torch.from_numpy(np.stack(xs).astype(np.int64)); return w[:, :-1], w[:, 1:].contiguous()
WEB = (DOM, MIX); TASK = (["prose"], [1.0])

EV = {}
@torch.no_grad()
def evaluate(fn, n=512):
    out = {}
    for k in DOM:
        if k not in EV:
            r = np.random.default_rng(999); a = A["test"][k]; i = r.integers(0, len(a) - T - 1, n)
            w = torch.from_numpy(np.stack([a[j:j + T + 1] for j in i]).astype(np.int64)); EV[k] = (w[:, :-1], w[:, 1:])
        x, y = EV[k]; tot = 0.
        for a_, b_ in zip(x.split(128), y.split(128)):
            tot += F.cross_entropy(fn(a_).reshape(-1, 256), b_.reshape(-1), reduction="sum").item()
        out[k] = tot / y.numel() / math.log(2)
    return {"task": round(out["prose"], 4), "web": round(sum(out[k] for k in DOM) / 3, 4), **{k: round(v, 4) for k, v in out.items()}}

def train(params, loss_fn, steps, lr, rng, data, wd=0.0, mask=None):
    opt = torch.optim.AdamW(params, lr=lr, betas=(.9, .95), weight_decay=wd)
    for s in range(steps):
        for g in opt.param_groups: g["lr"] = lr * min(1, (s + 1) / 50) * (.1 + .9 * .5 * (1 + math.cos(math.pi * s / steps)))
        x, y = batch(rng, *data); loss = loss_fn(x, y); opt.zero_grad(set_to_none=True); loss.backward()
        if mask is not None:
            for p, m in mask: p.grad.mul_(m)
        nn.utils.clip_grad_norm_(params, 1.); opt.step()
    return loss.item()

def ce(model): return lambda x, y: F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
def kd(student_logits_fn, teacher):
    def f(x, y):
        with torch.no_grad(): q = F.log_softmax(teacher(x), -1)
        p = F.log_softmax(student_logits_fn(x), -1)
        return F.kl_div(p, q, log_target=True, reduction="batchmean") / T
    return f

def get(name, build):
    path = f"{CK}/{name}.pt"
    if os.path.exists(path): return torch.load(path, weights_only=False)
    t0 = time.time(); m = build(); torch.save(m, path); print(f"built {name} in {time.time()-t0:.0f}s", flush=True); return m

def make_base():
    torch.manual_seed(SEED); m = GPT(G=1, d=d, L=L, h=h, V=256, T=T)
    train(list(m.parameters()), ce(m), PRE, 2e-3, np.random.default_rng(SEED * 7 + 1), WEB, wd=0.01); return m
def make_instr(base):
    m = copy.deepcopy(base); train(list(m.parameters()), ce(m), 400, 3e-4, np.random.default_rng(SEED * 7 + 2), TASK, wd=0.01); return m
def make_teacher():
    torch.manual_seed(SEED + 50); m = GPT(G=1, d=2 * d, L=L, h=h, V=256, T=T)
    train(list(m.parameters()), ce(m), TPRE, 1.5e-3, np.random.default_rng(SEED * 7 + 3), WEB, wd=0.01)
    train(list(m.parameters()), ce(m), 400, 3e-4, np.random.default_rng(SEED * 7 + 4), TASK, wd=0.01); return m

def merge(members):
    """Exact width merge of K identical-shape GPTs into one GPT(G=K): block-diagonal weights, logits = mean."""
    K = len(members); M = GPT(G=K, d=d, L=L, h=h, V=256, T=T); D = K * d
    with torch.no_grad():
        for p in M.parameters(): p.zero_()
        for g, m in enumerate(members):
            sl = slice(g * d, (g + 1) * d)
            M.emb.weight[:, sl] = m.emb.weight; M.pos[:, sl] = m.pos; M.nf.w[sl] = m.nf.w; M.head.weight[:, sl] = m.head.weight / K
            for B, b in zip(M.blocks, m.blocks):
                B.n1.w[sl] = b.n1.w; B.n2.w[sl] = b.n2.w
                for c in range(3): B.qkv.weight[c * D + g * d: c * D + (g + 1) * d, sl] = b.qkv.weight[c * d:(c + 1) * d]
                B.o.weight[sl, sl] = b.o.weight
                B.fc.weight[g * 4 * d:(g + 1) * 4 * d, sl] = b.fc.weight; B.pr.weight[sl, g * 4 * d:(g + 1) * 4 * d] = b.pr.weight
    return M

def connector_mask(M):
    """Trainable = off-diagonal blocks of every block linear (members' own blocks and everything else frozen)."""
    K = 2; D = K * d; params, mask = [], []
    for p in M.parameters(): p.requires_grad_(False)
    for B in M.blocks:
        for lin, (ob, ib) in ((B.qkv, (d, d)), (B.o, (d, d)), (B.fc, (4 * d, d)), (B.pr, (d, 4 * d))):
            W = lin.weight; m = torch.ones_like(W)
            nchunk = 3 if lin is B.qkv else 1; rows_per = W.shape[0] // nchunk
            for c in range(nchunk):
                for g in range(K):
                    m[c * rows_per + g * ob: c * rows_per + (g + 1) * ob, g * ib:(g + 1) * ib] = 0
            W.requires_grad_(True); params.append(W); mask.append((W, m))
    return params, mask

class Gate(nn.Module):
    """Per-token mixture of member logits; weights from the concatenated final hidden states; zero init = plain mean."""
    def __init__(self, members):
        super().__init__(); self.ms = members; self.g = nn.Linear(len(members) * d, len(members)); nn.init.zeros_(self.g.weight); nn.init.zeros_(self.g.bias)
        for m in members:
            for p in m.parameters(): p.requires_grad_(False)
    def forward(self, x):
        hs = [m.hidden(x) for m in self.ms]; zs = torch.stack([m.head(hh) for m, hh in zip(self.ms, hs)], -2)  # B T K V
        w = torch.softmax(self.g(torch.cat(hs, -1)), -1).unsqueeze(-1)
        return (w * zs).sum(-2)

def main():
    os.makedirs(CK, exist_ok=True); os.makedirs(RES, exist_ok=True)
    tag = f"s{SEED}_pre{PRE}"
    base = get(f"base_{tag}", make_base); instr = get(f"instr_{tag}", lambda: make_instr(base)); teacher = get(f"teacher_s{SEED}_t{TPRE}", make_teacher)
    for m in (base, instr, teacher): m.eval()
    R = {"seed": SEED, "pre": PRE, "heal_steps": H}
    R["base"] = evaluate(base); R["instr"] = evaluate(instr); R["teacher"] = evaluate(teacher)
    M0 = merge([instr, base]).eval()
    R["merge"] = evaluate(M0); print(tag, "base", R["base"]["task"], "instr", R["instr"]["task"], "merge", R["merge"]["task"], "teacher", R["teacher"]["task"], flush=True)
    lr_c = float(os.environ.get("LR_C", 1e-3)); lr_g = float(os.environ.get("LR_G", 3e-3)); lr_ft = float(os.environ.get("LR_FT", 3e-4))
    arms = {
        "conn_web": lambda: _conn(M0, "ce", WEB, lr_c),
        "conn_task": lambda: _conn(M0, "ce", TASK, lr_c),
        "conn_kd_web": lambda: _conn(M0, "kd", WEB, lr_c, teacher),
        "gate_task": lambda: _gate([instr, base], "ce", TASK, lr_g),
        "gate_kd_web": lambda: _gate([instr, base], "kd", WEB, lr_g, teacher),
        "ctl_ft_task": lambda: _ft(instr, "ce", TASK, lr_ft),
        "ctl_kd_web": lambda: _ft(instr, "kd", WEB, lr_ft, teacher),
        "conn_kd_task": lambda: _conn(M0, "kd", TASK, lr_c, teacher),
        "gate_kd_task": lambda: _gate([instr, base], "kd", TASK, lr_g, teacher),
        "ctl_kd_task": lambda: _ft(instr, "kd", TASK, lr_ft, teacher),
    }
    if os.environ.get("ARMS"): arms = {k: v for k, v in arms.items() if k in os.environ["ARMS"].split(",")}
    for name, fn in arms.items():
        t0 = time.time(); R[name] = fn(); R[name]["time_s"] = round(time.time() - t0)
        print(tag, name, R[name], flush=True)
    out = f"{RES}/heal_{tag}_h{H}.json"
    if os.path.exists(out): old = json.load(open(out)); old.update(R); R = old
    json.dump(R, open(out, "w"), indent=1)

def _conn(M0, obj, data, lr, teacher=None):
    M = copy.deepcopy(M0).train(); params, mask = connector_mask(M)
    loss = ce(M) if obj == "ce" else kd(M, teacher)
    train(params, loss, H, lr, np.random.default_rng(SEED * 7 + 11), data, mask=mask); M.eval(); return evaluate(M)
def _gate(members, obj, data, lr, teacher=None):
    G = Gate([copy.deepcopy(m) for m in members]); G.train()
    loss = ce(G) if obj == "ce" else kd(G, teacher)
    train(list(G.g.parameters()), loss, H, lr, np.random.default_rng(SEED * 7 + 11), data); G.eval(); return evaluate(G)
def _ft(model, obj, data, lr, teacher=None):
    m = copy.deepcopy(model).train(); loss = ce(m) if obj == "ce" else kd(m, teacher)
    train(list(m.parameters()), loss, H, lr, np.random.default_rng(SEED * 7 + 11), data, wd=0.01); m.eval(); return evaluate(m)

if __name__ == "__main__": main()
