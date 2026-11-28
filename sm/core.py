"""Core library: data, grouped GPT (supports function-preserving width merge), training.

A GroupedGPT of width G*d is organised as G "groups" of width d. Every linear map is a
full (G*d x G*d) matrix, but normalisation is per-group (GroupRMSNorm) and attention heads
never straddle groups. Consequently, if all off-diagonal blocks are zero, the network is
*exactly* G independent small GPTs run side-by-side, and an LM head equal to the
concatenation of the small heads scaled by 1/G yields the logit-average ensemble.
This is the basis of "Ensemble-to-Dense" growth (see paper/).
"""
import math, os, glob, hashlib, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- data
def build_corpus(out_dir="data", src_glob="/usr/lib/python3.13/**/*.py", max_bytes=None):
    """Byte-level corpus. Default: CPython stdlib (offline, reproducible). Each file is
    assigned to train/val by hash; train files also carry a 'domain' id = top-level package."""
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(f"{out_dir}/train.bin"):
        return
    files = sorted(glob.glob(src_glob, recursive=True))
    tr, va, dom = [], [], []
    root = src_glob.split("**")[0]
    for f in files:
        try:
            b = open(f, "rb").read()
        except Exception:
            continue
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        top = os.path.relpath(f, root).split(os.sep)[0]
        if h % 20 == 0:
            va.append(b)
        else:
            tr.append(b); dom.append(top)
    # domain shards: hash top-level package -> used for specialist workers
    tr_arr = np.frombuffer(b"".join(tr), dtype=np.uint8)
    va_arr = np.frombuffer(b"".join(va), dtype=np.uint8)
    offs = np.cumsum([0] + [len(b) for b in tr])
    tr_arr.tofile(f"{out_dir}/train.bin"); va_arr.tofile(f"{out_dir}/val.bin")
    json.dump({"offsets": offs.tolist(), "domains": dom}, open(f"{out_dir}/meta.json", "w"))
    print(f"corpus: train {len(tr_arr)/1e6:.1f}MB val {len(va_arr)/1e6:.2f}MB files {len(files)}")


class Data:
    def __init__(self, d="data", seq=128, shard=None, n_shards=1, shard_mode="random", seed=0):
        self.tr = np.fromfile(f"{d}/train.bin", dtype=np.uint8)
        self.va = np.fromfile(f"{d}/val.bin", dtype=np.uint8)
        self.seq = seq
        self.rng = np.random.default_rng(seed)
        self.idx = None
        if shard is not None and n_shards > 1:
            meta = json.load(open(f"{d}/meta.json"))
            offs, doms = meta["offsets"], meta["domains"]
            if shard_mode == "domain":  # contiguous split of sorted packages -> disjoint "domains"
                keys = sorted(set(doms))
                size = {k: 0 for k in keys}
                for i, k in enumerate(doms): size[k] += offs[i + 1] - offs[i]
                tot, acc, assign = sum(size.values()), 0, {}
                for k in keys:
                    assign[k] = min(int(acc / tot * n_shards), n_shards - 1); acc += size[k]
                sel = [i for i, k in enumerate(doms) if assign[k] == shard]
            else:  # random disjoint file shards (iid)
                sel = [i for i in range(len(doms)) if (i * 2654435761) % n_shards == shard]
            parts = [self.tr[offs[i]:offs[i + 1]] for i in sel]
            self.tr = np.concatenate(parts)

    def batch(self, bs, split="train"):
        a = self.tr if split == "train" else self.va
        ix = self.rng.integers(0, len(a) - self.seq - 1, bs)
        x = torch.from_numpy(np.stack([a[i:i + self.seq] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([a[i + 1:i + 1 + self.seq] for i in ix]).astype(np.int64))
        return x, y

    def val_batches(self, bs=64, n=40, seed=1234):
        r = np.random.default_rng(seed)
        out = []
        for _ in range(n):
            ix = r.integers(0, len(self.va) - self.seq - 1, bs)
            x = torch.from_numpy(np.stack([self.va[i:i + self.seq] for i in ix]).astype(np.int64))
            y = torch.from_numpy(np.stack([self.va[i + 1:i + 1 + self.seq] for i in ix]).astype(np.int64))
            out.append((x, y))
        return out

# ----------------------------------------------------------------------------- model
class GroupRMSNorm(nn.Module):
    def __init__(self, groups, d):
        super().__init__(); self.g, self.d = groups, d
        self.w = nn.Parameter(torch.ones(groups * d))
    def forward(self, x):
        s = x.shape
        x = x.view(*s[:-1], self.g, self.d)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x.view(s) * self.w


class Block(nn.Module):
    def __init__(self, G, d, h):
        super().__init__()
        D = G * d; self.G, self.d, self.h = G, d, h  # h heads per group
        self.n1, self.n2 = GroupRMSNorm(G, d), GroupRMSNorm(G, d)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.o = nn.Linear(D, D, bias=False)
        self.fc = nn.Linear(D, 4 * D, bias=False)
        self.pr = nn.Linear(4 * D, D, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).split(D, -1)
        nh = self.G * self.h; hd = D // nh
        q, k, v = (t.view(B, T, nh, hd).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.pr(F.gelu(self.fc(self.n2(x))))


class GPT(nn.Module):
    def __init__(self, G=1, d=128, L=4, h=4, V=256, T=128):
        super().__init__()
        self.cfg = dict(G=G, d=d, L=L, h=h, V=V, T=T)
        D = G * d
        self.emb = nn.Embedding(V, D); self.pos = nn.Parameter(torch.zeros(T, D))
        self.blocks = nn.ModuleList([Block(G, d, h) for _ in range(L)])
        self.nf = GroupRMSNorm(G, d)
        self.head = nn.Linear(D, V, bias=False)
        self.apply(self._init)
        for b in self.blocks:
            for lin in (b.o, b.pr):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * L))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def hidden(self, idx):
        x = self.emb(idx) + self.pos[: idx.shape[1]]
        for b in self.blocks: x = b(x)
        return self.nf(x)

    def forward(self, idx, y=None):
        logits = self.head(self.hidden(idx))
        if y is None: return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

    def nparams(self): return sum(p.numel() for p in self.parameters())

# ----------------------------------------------------------------------------- merge
def _bd(mats, D_in_each, D_out_each, chunks=1):
    """Block-diagonal assemble of per-model weight matrices. For fused qkv/fc we place blocks
    chunk-wise so that the output layout of the merged layer is [q_all | k_all | v_all]."""
    G = len(mats)
    W = torch.zeros(chunks * G * D_out_each, G * D_in_each)
    for c in range(chunks):
        for g, M in enumerate(mats):
            blk = M[c * D_out_each:(c + 1) * D_out_each]
            W[c * G * D_out_each + g * D_out_each: c * G * D_out_each + (g + 1) * D_out_each,
              g * D_in_each:(g + 1) * D_in_each] = blk
    return W


@torch.no_grad()
def merge_width(smalls):
    """Function-preserving Ensemble-to-Dense merge: G small GPTs (same cfg) -> one GPT of width
    G*d whose output equals the logit-average of the smalls. Returns (model, mask) where mask
    marks the block-diagonal ("expert") parameters for each weight."""
    c = smalls[0].cfg; G, d, L = len(smalls), c["d"], c["L"]
    g0 = c["G"]; de = g0 * d  # inputs may themselves be grouped (hierarchical merge)
    big = GPT(G=G * g0, d=d, L=L, h=c["h"], V=c["V"], T=c["T"])
    cat = lambda ts: torch.cat(ts, -1)
    big.emb.weight.copy_(cat([m.emb.weight for m in smalls]))
    big.pos.copy_(cat([m.pos for m in smalls]))
    big.nf.w.copy_(cat([m.nf.w for m in smalls]))
    big.head.weight.copy_(cat([m.head.weight for m in smalls]) / G)
    for l in range(L):
        B = big.blocks[l]; S = [m.blocks[l] for m in smalls]
        B.n1.w.copy_(cat([s.n1.w for s in S])); B.n2.w.copy_(cat([s.n2.w for s in S]))
        B.qkv.weight.copy_(_bd([s.qkv.weight for s in S], de, de, chunks=3))
        B.o.weight.copy_(_bd([s.o.weight for s in S], de, de))
        B.fc.weight.copy_(_bd([s.fc.weight for s in S], de, 4 * de))
        B.pr.weight.copy_(_bd([s.pr.weight for s in S], 4 * de, de))
    return big


def offdiag_mask(W, G, chunks=1):
    """1 on off-diagonal (cross-group) blocks of a merged weight."""
    out, inp = W.shape; do, di = out // (G * chunks), inp // G
    M = torch.ones_like(W)
    for c in range(chunks):
        for g in range(G):
            M[c * G * do + g * do: c * G * do + (g + 1) * do, g * di:(g + 1) * di] = 0
    return M

# ----------------------------------------------------------------------------- train
@torch.no_grad()
def evaluate(model_or_fn, vb):
    tot = 0.0
    for x, y in vb:
        if callable(model_or_fn) and not isinstance(model_or_fn, nn.Module):
            lg = model_or_fn(x)
        else:
            lg = model_or_fn(x)
        tot += F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1)).item()
    return tot / len(vb) / math.log(2)  # bits per byte


def train(model, data, steps, bs=32, lr=3e-3, warm=50, vb=None, eval_every=0, params=None,
          grad_hook=None, log=None, min_lr_frac=0.1, wd=0.0):
    params = list(params) if params is not None else [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=wd)
    hist, t0 = [], time.time()
    for s in range(steps):
        f = min(1, (s + 1) / warm) if warm else 1.0
        cos = min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * s / max(1, steps)))
        for gp in opt.param_groups: gp["lr"] = lr * f * cos
        x, y = data.batch(bs)
        loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        if grad_hook: grad_hook()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if vb is not None and eval_every and ((s + 1) % eval_every == 0 or s == steps - 1):
            model.eval(); v = evaluate(model, vb); model.train()
            hist.append((s + 1, v))
            if log: log(f"  step {s+1} train {loss.item()/math.log(2):.3f} val {v:.4f} ({time.time()-t0:.0f}s)")
    return hist


# ----------------------------------------------------------------------------- low-rank connectors
class LRLinear(nn.Module):
    """Frozen (block-diagonal) base weight + trainable low-rank delta B@A (B zero-init), so the
    function is unchanged at init. The delta is dense, i.e. it can connect all groups."""
    def __init__(self, base: nn.Linear, r: int):
        super().__init__()
        self.base = base; base.weight.requires_grad_(False)
        o, i = base.weight.shape
        self.A = nn.Parameter(torch.randn(r, i) / math.sqrt(i))
        self.B = nn.Parameter(torch.zeros(o, r))
    def forward(self, x):
        return self.base(x) + (x @ self.A.t()) @ self.B.t()


def add_lowrank(big, r):
    """Freeze all weights of a merged model, attach rank-r connectors to every block linear;
    norms and head stay trainable. Returns list of trainable params."""
    for p_ in big.parameters(): p_.requires_grad_(False)
    for b in big.blocks:
        for n in ("qkv", "o", "fc", "pr"):
            setattr(b, n, LRLinear(getattr(b, n), r))
        b.n1.w.requires_grad_(True); b.n2.w.requires_grad_(True)
    big.nf.w.requires_grad_(True); big.head.weight.requires_grad_(True)
    return [p_ for p_ in big.parameters() if p_.requires_grad]
