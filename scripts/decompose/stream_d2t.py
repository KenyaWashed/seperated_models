"""Layer-wise STREAMING Dense-to-Topology decomposition of LLMs that do not fit in memory (tested up to 36B on 15 GB RAM).

Weights are fetched one safetensors shard at a time and deleted once used, so the peak memory is about one decoder
layer, and the peak disk is about one shard. The original model and every decomposed variant are evaluated in the
same pass: each variant has its own hidden-state stream and is propagated layer by layer through its masked copy
of the layer.
  pass 1 (--rD cousage): dense calibration forward. It accumulates the residual co-usage matrix C (D x D) and then
                         clusters the residual stream into K balanced groups (one partition shared by all layers).
  pass 2: per layer, calibration statistics give the importance and the neuron groups (given rD), and then the masks.
          Every variant's eval stream goes through its masked layer. At the end: final norm + LM head give the
          perplexity of every variant.
  python scripts/decompose/stream_d2t.py --model ByteDance-Seed/Seed-OSS-36B-Base --configs dense,w:0.5,K4:cycle,K8:hypercube
"""
import argparse, json, math, os, sys, time, gc
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.merge import topology  # noqa: E402
from e2d.decompose import balanced_assign, onehot  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--configs", default="dense,w:0.5,K4:cycle,K4:cycle:rand,K8:hypercube,K2:none")
p.add_argument("--calib", type=int, default=8); p.add_argument("--eval_tokens", type=int, default=4096)
p.add_argument("--seq", type=int, default=512); p.add_argument("--rD", default="cousage", choices=["cousage", "random"])
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); p.add_argument("--out", default="results/s35_stream")
p.add_argument("--shard_dir", default=None); p.add_argument("--threads", type=int, default=4)
p.add_argument("--max_layers", type=int, default=None, help="debug: only the first n layers (perplexity then meaningless)")
a = p.parse_args()
torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True); dev = a.device
DT = torch.float32 if dev == "cpu" else torch.float16
tag = a.model.split("/")[-1]; logf = open(f"{a.out}/log_{tag}.txt", "a")
def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from datasets import load_dataset

cfg = AutoConfig.from_pretrained(a.model); cfg._attn_implementation = "sdpa"
with torch.device("meta"): M = AutoModelForCausalLM.from_config(cfg)
L = cfg.num_hidden_layers if a.max_layers is None else a.max_layers
SD = a.shard_dir or f"/tmp/stream_shards/{tag}"; os.makedirs(SD, exist_ok=True)
try: wmap = json.load(open(hf_hub_download(a.model, "model.safetensors.index.json")))["weight_map"]
except Exception:
    f = hf_hub_download(a.model, "model.safetensors", local_dir=SD)
    with safe_open(f, "pt") as h: wmap = {k: "model.safetensors" for k in h.keys()}


class Shards:  # download on demand, delete when every tensor of the shard has been consumed
    def __init__(s): s.left = {}; [s.left.setdefault(v, set()).add(k) for k, v in wmap.items()]; s.ndl = 0
    def get(s, names):
        out = {}
        for fn in sorted({wmap[n] for n in names}):
            path = hf_hub_download(a.model, fn, local_dir=SD); s.ndl += 1
            with safe_open(path, "pt") as h:
                for n in names:
                    if wmap[n] == fn: out[n] = h.get_tensor(n)
        return out
    def done(s, names, keep_files=False):
        for n in names:
            fn = wmap[n]; s.left[fn].discard(n)
            if not s.left[fn] and not keep_files and os.path.exists(f"{SD}/{fn}"): os.remove(f"{SD}/{fn}")


def materialize(mod, prefix, sh, keep=False):
    names = [n for n in wmap if n.startswith(prefix)]
    sd = {n[len(prefix):]: t.to(DT) for n, t in sh.get(names).items()}
    mod.to_empty(device=dev); mod.load_state_dict(sd, strict=False); sh.done(names, keep_files=keep); return mod


tok = AutoTokenizer.from_pretrained(a.model)
wt = lambda s: load_dataset("Salesforce/wikitext", data_files={s: f"wikitext-2-raw-v1/{s}-*.parquet"}, split=s)
test = torch.tensor(tok("\n\n".join(wt("test")["text"]))["input_ids"][:a.eval_tokens + 1])
tr = torch.tensor(tok("\n\n".join(wt("train")["text"][:20000]))["input_ids"])
Xc = torch.stack([tr[i * a.seq:(i + 1) * a.seq] for i in range(a.calib)])
ne = (len(test) - 1) // a.seq
Xe = torch.stack([test[i * a.seq:(i + 1) * a.seq] for i in range(ne)]); Ye = torch.stack([test[i * a.seq + 1:(i + 1) * a.seq + 1] for i in range(ne)])
rot = type(M.model.rotary_emb)(config=cfg, device=dev)
pos = torch.arange(a.seq, device=dev)[None]
with torch.no_grad(): PE = rot(torch.zeros(1, a.seq, 1, device=dev, dtype=DT), pos)


@torch.no_grad()
def run(layer, H, bs=4):
    out = torch.empty_like(H)
    for i in range(0, len(H), bs):
        h = H[i:i + bs].to(dev); o = layer(h, attention_mask=None, position_ids=pos, position_embeddings=PE)
        out[i:i + bs] = (o[0] if isinstance(o, tuple) else o).to(H.device)
    return out


@torch.no_grad()
def layer_stats(layer, H):
    ex2, eh2 = [0.0], [0.0]
    h1 = layer.mlp.gate_proj.register_forward_pre_hook(lambda m, x: ex2.__setitem__(0, ex2[0] + x[0].float().pow(2).reshape(-1, x[0].shape[-1]).sum(0)))
    h2 = layer.mlp.down_proj.register_forward_pre_hook(lambda m, x: eh2.__setitem__(0, eh2[0] + x[0].float().pow(2).reshape(-1, x[0].shape[-1]).sum(0)))
    out = run(layer, H); h1.remove(); h2.remove(); n = H.shape[0] * H.shape[1]
    m = layer.mlp; e1, e2 = (ex2[0] / n).cpu(), (eh2[0] / n).cpu()
    Sup = (m.gate_proj.weight.float().cpu().pow(2) + m.up_proj.weight.float().cpu().pow(2)) * e1[None, :]
    Sdn = m.down_proj.weight.float().cpu().pow(2) * e2[None, :]
    return out, Sup, Sdn


def balanced_cluster(C, K, iters=20, seed=0):
    """Balanced spectral clustering of the residual co-usage matrix into K equal groups."""
    d = C.diag().clamp_min(1e-12).rsqrt(); Cn = d[:, None] * C * d[None, :]
    _, V = torch.linalg.eigh(Cn.double()); E = V[:, -K:].float(); E = E / E.norm(dim=1, keepdim=True).clamp_min(1e-12)
    g = torch.Generator().manual_seed(seed); r = torch.randperm(len(E), generator=g) % K
    for _ in range(iters):
        cent = torch.stack([E[r == k].mean(0) for k in range(K)]); r = balanced_assign(E @ cent.T, K)
    return r


cfgs = a.configs.split(","); D = cfg.hidden_size; sh = Shards(); t0 = time.time()
embed = materialize(M.model.embed_tokens, "model.embed_tokens.", sh)
Ks = sorted({int(c.split(":")[0][1:]) for c in cfgs if c.startswith("K")})
rDs, g = {}, torch.Generator().manual_seed(0)
if a.rD == "cousage" and Ks:  # ---- pass 1: dense calibration forward, residual co-usage
    with torch.no_grad(): Hc = embed(Xc.to(dev)).to("cpu", DT)
    C = torch.zeros(D, D)
    for i in range(L):
        lay = materialize(M.model.layers[i], f"model.layers.{i}.", sh)
        Hc, Sup, Sdn = layer_stats(lay, Hc)
        Su, Sd = Sup / Sup.sum(), Sdn / Sdn.sum()
        C += Su.T @ Su + Sd @ Sd.T; lay.to("meta"); del Sup, Sdn, Su, Sd; gc.collect()
        log(f"pass1 layer {i+1}/{L} ({time.time()-t0:.0f}s)")
    for K in Ks: rDs[K] = balanced_cluster(C, K)
    sh = Shards(); embed = materialize(M.model.embed_tokens, "model.embed_tokens.", sh)  # pass 2 re-downloads
for K in Ks: rDs.setdefault(K, torch.randperm(D, generator=g) % K)
rDr = {K: torch.randperm(D, generator=g) % K for K in Ks}  # for the ':rand' control
# ---- pass 2
with torch.no_grad():
    Hc = embed(Xc.to(dev)).to("cpu", DT); He0 = embed(Xe.to(dev)).to("cpu", DT)
He = {c: He0.clone() for c in cfgs}; del He0
stats = {c: {"mass": 0.0, "kept": 0, "total": 0} for c in cfgs}; massT = 0.0
for i in range(L):
    lay = materialize(M.model.layers[i], f"model.layers.{i}.", sh)
    Hc, Sup, Sdn = layer_stats(lay, Hc); m = lay.mlp
    W0 = [m.gate_proj.weight.data.clone(), m.up_proj.weight.data.clone(), m.down_proj.weight.data.clone()]
    tot = (Sup.sum() + Sdn.sum()).item(); massT += tot
    for c in cfgs:
        if c == "dense": masks = None
        elif c.startswith("w:"):
            s = Sup.sum(1) + Sdn.sum(0); keep = torch.zeros_like(s, dtype=torch.bool); keep[s.topk(int(round(float(c[2:]) * len(s)))).indices] = True
            masks = (keep[:, None].expand_as(Sup), keep[:, None].expand_as(Sup), keep[None, :].expand_as(Sdn))
        else:
            parts = c.split(":"); K = int(parts[0][1:]); A = topology(parts[1], K)
            Al = torch.tensor(A, dtype=torch.float) + torch.eye(K); rand = len(parts) > 2 and parts[2] == "rand"
            rD = rDr[K] if rand else rDs[K]
            rI = (torch.randperm(Sup.shape[0], generator=g) % K) if rand else balanced_assign((Sup @ onehot(rD, K)) @ Al.T + (Sdn.T @ onehot(rD, K)) @ Al, K)
            Alb = Al > 0; masks = (Alb[rI][:, rD], Alb[rI][:, rD], Alb[rD][:, rI])
        if masks is not None:
            with torch.no_grad():
                for w, w0, mk in zip((m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight), W0, masks): w.copy_(w0 * mk.to(dev, w0.dtype))
            stats[c]["mass"] += ((Sup * masks[0]).sum() + (Sdn * masks[2]).sum()).item()
            stats[c]["kept"] += int(masks[0].sum() * 2 + masks[2].sum())
        else: stats[c]["mass"] += tot; stats[c]["kept"] += 3 * Sup.numel()
        stats[c]["total"] += 3 * Sup.numel()
        He[c] = run(lay, He[c])
        if masks is not None:
            with torch.no_grad():
                for w, w0 in zip((m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight), W0): w.copy_(w0)
    lay.to("meta"); del Sup, Sdn, W0; gc.collect()
    err = {c: round(((He[c] - He["dense"]).norm() / He["dense"].norm()).item(), 4) for c in cfgs if c != "dense"} if "dense" in cfgs else {}
    log(f"pass2 layer {i+1}/{L} rel.err {err} ({time.time()-t0:.0f}s)")
# ---- head
norm = materialize(M.model.norm, "model.norm.", sh)
if "lm_head.weight" in wmap: head = materialize(M.lm_head, "lm_head.", sh).weight
else: head = embed.weight
res = {"model": a.model, "layers": L, "eval_tokens": ne * a.seq, "rD": a.rD}
with torch.no_grad():
    for c in cfgs:
        nll = 0.0
        for j in range(ne):
            lg = (norm(He[c][j:j + 1].to(dev)) @ head.T).float()[0]
            nll += torch.nn.functional.cross_entropy(lg, Ye[j].to(dev), reduction="sum").item()
        res[c] = {"ppl": math.exp(nll / (ne * a.seq)), "mlp_frac": stats[c]["kept"] / stats[c]["total"], "mass_kept": stats[c]["mass"] / massT}
        log(f"{c}: {res[c]}")
res["seconds"] = time.time() - t0
json.dump(res, open(f"{a.out}/res_{tag}_{a.rD}.json", "w"), indent=1); log("STREAM_DONE")
