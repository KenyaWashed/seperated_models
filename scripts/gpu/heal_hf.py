"""E2D on pretrained HF models (GPU). Width-merge K same-architecture checkpoints (exact logit ensemble at init) and
heal ONLY low-rank connectors on FineWeb-Edu; the members stay frozen.
  python scripts/gpu/heal_hf.py --members Qwen/Qwen2.5-0.5B,Qwen/Qwen2.5-0.5B-Instruct --kind cross --r 64 --steps 2000
  --kind diag spends the same connector budget on per-member LoRA (the control); --steps 0 saves the plain ensemble.
Writes <out>.pt (connector weights + recipe); evaluate it with  python scripts/gpu/evaluate.py <out>.pt"""
import argparse, json, math, os, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.hf_merge import merge_hf, add_connectors, CrossLinear, set_member_weights  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--members", required=True); p.add_argument("--kind", default="cross")
p.add_argument("--r", type=int, default=64); p.add_argument("--steps", type=int, default=2000)
p.add_argument("--bs", type=int, default=8); p.add_argument("--T", type=int, default=1024); p.add_argument("--accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--out", default="/kaggle/working/hf_cross")
p.add_argument("--data", default="HuggingFaceFW/fineweb-edu:sample-10BT"); p.add_argument("--hours", type=float, default=8.5)
p.add_argument("--mix", type=float, default=0.0, help="fraction of documents from the suite's TRAIN splits (e2d/bench_mix.py)")
p.add_argument("--distill", type=float, default=0.0, help="weight of KL(ensemble || merged): the exact merge with connectors OFF is the teacher")
p.add_argument("--target", default="ensemble", choices=["ensemble", "minCE"], help="distillation target: the ensemble (connectors off) or, per token, the member that gives the gold token the highest probability (MinCE, FuseLLM arXiv 2401.10491)")
p.add_argument("--distill_decay", action="store_true", help="anneal the distillation weight linearly to 0 over the run")
p.add_argument("--layers", default="", help="decoder layers that get connectors, e.g. 0,6,12,18 (default all)")
p.add_argument("--fit_weights", action="store_true", help="training-free: grid-search member logit weights on held-out wikitext before healing"); p.add_argument("--tie", action="store_true", help="tie the merged LM head to the embedding (exact; ~K*V*D fewer parameters)"); p.add_argument("--device", default="cuda"); p.add_argument("--val_tokens", type=int, default=65 * 1024); a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
dev = a.device; torch.manual_seed(0); names = a.members.split(",")
tok = AutoTokenizer.from_pretrained(names[0])
half = torch.float16 if dev == "cuda" else torch.float32
big = merge_hf([AutoModelForCausalLM.from_pretrained(n, dtype=half) for n in names], dtype=half, tie=a.tie)  # fp16 merge on GPU runs
LAYERS = [int(v) for v in a.layers.split(",") if v] or None
big = big.to(half).to(dev); params = add_connectors(big, r=a.r, kind=a.kind, layers=LAYERS)
for q in params: q.data = q.data.float()
n_eff = sum((m.B.numel() if m.bus else m.M.sum().item() * m.dout * m.r) + m.K * m.r * m.din for m in big.modules() if hasattr(m, "M"))
print(f"merged {len(names)} members; connector params (effective) {n_eff/1e6:.2f}M", flush=True)

w = load_dataset("Salesforce/wikitext", data_files={"validation": "wikitext-103-raw-v1/validation-*.parquet"}, split="validation")
vt = torch.tensor(tok("".join(w["text"][:4000]))["input_ids"][:a.val_tokens + 1])


@torch.no_grad()
def val():
    big.eval(); n = (len(vt) - 1) // a.T; tot = 0.0
    for i in range(n):
        x, y = vt[i * a.T:(i + 1) * a.T][None].to(dev), vt[i * a.T + 1:(i + 1) * a.T + 1].to(dev)
        with torch.autocast(dev, dtype=half, enabled=dev == "cuda"): lg = big(x).logits[0]
        tot += F.cross_entropy(lg.float(), y).item()
    big.train(); return tot / n


def parquet_docs(repo, path, buffer=2000):
    """Documents of one dataset parquet file, shuffled through a buffer; downloads the file once."""
    import random as _r, pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    f = pq.ParquetFile(hf_hub_download(repo, path, repo_type="dataset")); rng = _r.Random(0); buf = []
    for _ in range(100):  # epochs
        for b in f.iter_batches(batch_size=1000, columns=["text"]):
            for t in b.column(0).to_pylist():
                buf.append(t)
                if len(buf) >= buffer: yield {"text": buf.pop(rng.randrange(len(buf)))}


def stream():
    if a.data == "wikitext103":  # light: 2 small parquet files loaded once (FineWeb streaming can hold GBs of row groups)
        import random as _r
        ds = load_dataset("Salesforce/wikitext", data_files={"train": "wikitext-103-raw-v1/train-*.parquet"}, split="train")
        txt = ds["text"]; blocks = ["".join(txt[i:i + 200]) for i in range(0, len(txt), 200)]; _r.Random(0).shuffle(blocks)
        ds = ({"text": b} for _ in range(1000) for b in blocks)
    elif a.data.startswith("HuggingFaceFW/fineweb-edu"):  # one 2.15 GB shard read with pyarrow: no datasets streaming,
        ds = parquet_docs("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet")  # which hung on Kaggle (hub 2.x)
    else:
        name, cfg = (a.data.split(":") + [None])[:2]
        ds = load_dataset(name, name=cfg, split="train", streaming=True).shuffle(seed=0, buffer_size=1000)
    buf, need = [], a.bs * (a.T + 1); eot = tok.eos_token_id or 0
    import random; rng = random.Random(0)
    if a.mix > 0:
        from e2d.bench_mix import stream as bstream
        bs_ = bstream()
    for ex in ds:
        txt = next(bs_) if a.mix > 0 and rng.random() < a.mix else ex["text"]  # mix = fraction of DOCUMENTS (suite docs are short)
        buf += tok(txt)["input_ids"] + [eot]
        while len(buf) >= need:
            t = torch.tensor(buf[:need]).view(a.bs, a.T + 1); buf = buf[need:]; yield t[:, :-1], t[:, 1:]


@torch.no_grad()
def teacher_minCE(x, y):
    """Per token, the probabilities of the member that gives the gold token the highest probability (connectors off).
    Member k's logits are K * h_k U_k^T: the merged head is the mean of the members' heads (or the tied embedding with
    the 1/K folded into the final norm), so each member's own logits come from its slice of the final hidden state."""
    H = big.model(input_ids=x).last_hidden_state.float().view(-1, big.config.hidden_size)
    W = big.lm_head.weight; K = big.e2d_K; D = big.config.hidden_size // K; Y = y.reshape(-1, 1)
    out = []
    for c in range(0, H.shape[0], 128):  # token chunks: a full-vocab fp32 tensor per member at once OOMs a 16 GB T4
        h, yy = H[c:c + 128], Y[c:c + 128]; best, best_s = None, None
        for k in range(K):
            lp = (K * (h[:, k * D:(k + 1) * D] @ W[:, k * D:(k + 1) * D].float().t())).log_softmax(-1); s_ = lp.gather(1, yy).squeeze(1)
            if best is None: best, best_s = lp.exp(), s_
            else:
                m = s_ > best_s; best[m] = lp[m].exp(); best_s = torch.where(m, s_, best_s)
            del lp
        out.append(best)
    return torch.cat(out)


@torch.no_grad()
def fit_weights(n_tok=16384, step=0.1):
    """Grid over the simplex (step 0.1) of member weights minimising held-out next-token loss of sum_k w_k z_k."""
    import itertools
    K = big.e2d_K; D = big.config.hidden_size // K; W = big.lm_head.weight; g = round(1 / step)
    grid = [c for c in itertools.product(range(g + 1), repeat=K) if sum(c) == g]
    tot = torch.zeros(len(grid)); n = 0; CrossLinear.off = True; big.eval()
    for i in range(min(n_tok, len(vt) - 1) // a.T):
        x, y = vt[i * a.T:(i + 1) * a.T][None].to(dev), vt[i * a.T + 1:(i + 1) * a.T + 1].to(dev)
        h = big.model(input_ids=x).last_hidden_state.float()[0]
        Z = torch.stack([K * (h[:, k * D:(k + 1) * D] @ W[:, k * D:(k + 1) * D].float().t()) for k in range(K)])  # K,T,V
        for j, c in enumerate(grid):
            z = sum(ci * step * Z[k] for k, ci in enumerate(c))
            tot[j] += F.cross_entropy(z, y, reduction="sum").item()
        n += len(y); del Z
    CrossLinear.off = False; big.train()
    spread = torch.tensor([sum((ci - g / K) ** 2 for ci in c) for c in grid]); j = int((tot + 1e-6 * spread).argmin())  # ties -> most uniform
    w = [ci * step for ci in grid[j]]; eq = tot[[i for i, c in enumerate(grid) if len(set(c)) == 1] or [j]].min() / n
    print(f"fitted member weights {w}: held-out loss {tot[j]/n:.4f} (equal weights {eq:.4f})", flush=True)
    return w


WEIGHTS = None


def save():
    state = {k: v.detach().cpu().clone() for k, v in big.state_dict().items() if k.endswith(".A") or k.endswith(".B")}
    torch.save({"e2d_hf": True, "members": names, "kind": a.kind, "r": a.r, "tie": a.tie, "layers": LAYERS, "state": state, "steps_done": DONE, "weights": WEIGHTS}, a.out + ".pt")


def watchdog():  # a stalled data source blocks next(it), so the per-step time check never runs: stop from outside
    while time.time() - T_START < a.hours * 3600 + 900: time.sleep(30)
    print("watchdog: time budget exceeded by 15 min, exiting with the last saved checkpoint", flush=True); os._exit(3)


assert not (a.fit_weights and a.target == "minCE"), "MinCE reads unweighted member logits"
if a.fit_weights: WEIGHTS = fit_weights(); set_member_weights(big, WEIGHTS)
import threading; T_START = time.time(); DONE = 0; threading.Thread(target=watchdog, daemon=True).start()
res = {"members": names, "kind": a.kind, "r": a.r, "connector_params": n_eff, "val0": val(), "hist": []}
print(f"val loss at init (= ensemble) {res['val0']:.4f}", flush=True); save()
opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
scaler = torch.amp.GradScaler(enabled=dev == "cuda"); it = stream(); t0 = time.time(); step = 0
for step in range(a.steps):
    if time.time() - t0 > a.hours * 3600: print("time budget reached", flush=True); break
    lr = a.lr * min(1, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    for g in opt.param_groups: g["lr"] = lr
    for _ in range(a.accum):
        x, y = next(it); x, y = x.to(dev), y.to(dev)
        with torch.autocast(dev, dtype=half, enabled=dev == "cuda"):
            if a.distill > 0:  # self-distillation: keep the ensemble's knowledge while the connectors adapt.
                # CE(y) + lam*KL(p_t || p) = (1+lam) * CE_soft(q) + const, q = (onehot(y) + lam*p_t)/(1+lam): ONE soft-target
                # cross-entropy, teacher probabilities built in place (151k-vocab logits OOM otherwise)
                lam = a.distill * (1 - step / a.steps if a.distill_decay else 1.0)
                CrossLinear.off = True
                with torch.no_grad():
                    q = (teacher_minCE(x, y) if a.target == "minCE" else big(x).logits.float().view(-1, big.config.vocab_size).softmax(-1)).mul_(lam)
                    q.scatter_add_(1, y.reshape(-1, 1), torch.ones_like(y.reshape(-1, 1), dtype=q.dtype)).div_(1 + lam)
                CrossLinear.off = False
                loss = (1 + lam) * F.cross_entropy(big(x).logits.float().view(-1, big.config.vocab_size), q); del q
            else: loss = F.cross_entropy(big(x).logits.float().view(-1, big.config.vocab_size), y.reshape(-1))
            loss = loss / a.accum
        scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    DONE = step + 1
    if step + 1 in (1, 10, 50): print(f"step {step+1} train {loss.item()*a.accum:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if (step + 1) % 100 == 0 or step + 1 == a.steps:
        v = val(); res["hist"].append((step + 1, v)); print(f"step {step+1} train {loss.item()*a.accum:.4f} val {v:.4f} ({time.time()-t0:.0f}s)", flush=True)
        save()
res["val"] = val() if a.steps else res["val0"]; res["steps_done"] = step + 1 if a.steps else 0
save()
json.dump(res, open(a.out + ".json", "w"), indent=1); print("RESULT", json.dumps({k: v for k, v in res.items() if k != "hist"}), flush=True)
sys.stdout.flush(); os._exit(0)  # do not wait for streaming-data threads at interpreter exit
