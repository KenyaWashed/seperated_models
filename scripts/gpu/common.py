"""Shared pieces of the GPU-scale E2D pipeline (Kaggle / Colab): presets, FineWeb-Edu streaming with the
GPT-2 BPE tokenizer, mixed precision, resumable training loop."""
import math, os, sys, time, json
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d import GPT, merge_width, offdiag_mask  # noqa: E402

V = 50304  # GPT-2 vocab (50257) padded to a multiple of 64
# Each preset: K workers of width d -> merged width K*d with K*h heads.
PRESETS = {
    "gpt2s": dict(K=4, d=192, L=12, h=3, T=1024),  # merged 768 x 12 layers, 12 heads = GPT-2 small (124M) shape
    "gpt2m": dict(K=4, d=256, L=24, h=4, T=1024),  # merged 1024 x 24 layers, 16 heads = GPT-2 medium (350M) shape
    "tiny":  dict(K=2, d=32, L=2, h=1, T=64),       # CPU smoke test
}
# override for quick tests, e.g. E2D_DATASET="Salesforce/wikitext:wikitext-103-raw-v1"
DATASET = tuple(os.environ.get("E2D_DATASET", "HuggingFaceFW/fineweb-edu:sample-10BT").split(":"))


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("openai-community/gpt2")


def batches(bs, T, rank=0, world=1, seed=0, state=None):
    """Infinite stream of (x, y) LongTensor batches of shape (bs, T) from FineWeb-Edu.
    rank/world gives each worker a DISJOINT subset of the parquet shards (no communication)."""
    from datasets import load_dataset
    from datasets.distributed import split_dataset_by_node
    tok = tokenizer(); eot = tok.eos_token_id
    ds = load_dataset(DATASET[0], name=DATASET[1], split="train", streaming=True)
    if world > 1: ds = split_dataset_by_node(ds, rank=rank, world_size=world)
    ds = ds.shuffle(seed=seed, buffer_size=int(os.environ.get("E2D_SHUFFLE", 1000)))
    if state is not None: ds.load_state_dict(state)
    buf, need = [], bs * (T + 1)
    while True:
        for ex in ds:
            if not ex["text"].strip(): continue
            buf.extend(tok(ex["text"])["input_ids"]); buf.append(eot)
            while len(buf) >= need:
                t = torch.tensor(buf[:need]).view(bs, T + 1); buf = buf[need:]
                yield t[:, :-1].contiguous(), t[:, 1:].contiguous(), ds.state_dict()


def val_tokens(n=200_000):
    """Fixed validation set shared by every run: the first n GPT-2 tokens of WikiText-103 validation."""
    from datasets import load_dataset
    w = load_dataset("Salesforce/wikitext", data_files={"validation": "wikitext-103-raw-v1/validation-*.parquet"}, split="validation")
    return torch.tensor(tokenizer()("".join(w["text"]))["input_ids"][:n])


@torch.no_grad()
def val_loss(model, vt, T, dev, amp, bs=8):
    model.eval(); n = (len(vt) - 1) // T; tot = 0.0
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n))
        x = torch.stack([vt[j * T:(j + 1) * T] for j in idx]).to(dev)
        y = torch.stack([vt[j * T + 1:(j + 1) * T + 1] for j in idx]).to(dev)
        with amp: tot += model(x, y).item() * len(idx)
    model.train(); return tot / n


def amp_ctx(dev):
    if dev.startswith("cuda"):
        bf16 = torch.cuda.get_device_capability()[0] >= 8  # A100/L4/H100: bf16; T4/P100: fp16 + loss scaling
        dt = torch.bfloat16 if bf16 else torch.float16
        return torch.autocast("cuda", dtype=dt), dt
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=False), torch.float32


def flops_per_token(cfg):
    D = cfg["G"] * cfg["d"]; L = cfg["L"]
    return 6 * (12 * L * D * D + V * D) + 12 * L * cfg["T"] * D  # matmuls (+head) + attention


def train(model, data, steps, lr, ckpt, dev, accum=1, warm=500, wd=0.1, grad_hook=None, params=None,
          vt=None, eval_every=1000, log=print, net=None, main=True, min_lr_frac=0.1, max_hours=None):
    """Resumable AdamW + cosine loop. `ckpt` is rewritten every `eval_every` steps so a killed
    Kaggle/Colab session can resume exactly (model, optimizer, scaler, data position)."""
    amp, dt = amp_ctx(dev)
    params = params if params is not None else [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.dim() >= 2]; nodecay = [p for p in params if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": nodecay, "weight_decay": 0}],
                            lr=lr, betas=(0.9, 0.95), fused=dev.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
    net = net or model; step, hist = 0, []
    if ckpt and os.path.exists(ckpt):
        s = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(s["state"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        step, hist = s["step"], s["hist"]; data = data(s.get("data")); log(f"resumed at step {step}")
    else: data = data(None)
    t0, dstate = time.time(), None
    while step < steps:
        f = step / max(1, warm) if step < warm else min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for g in opt.param_groups: g["lr"] = lr * f
        for _ in range(accum):
            x, y, dstate = next(data)
            with amp: loss = net(x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)) / accum
            scaler.scale(loss).backward()
        if grad_hook: grad_hook()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); step += 1
        if max_hours and step == 30:  # fit the run into the session limit (Kaggle: 12 h) using measured speed
            per = (time.time() - t0) / 30; fit = int(max_hours * 3600 / per)
            if fit < steps: log(f"time budget: {per:.2f}s/step -> capping {steps} -> {fit} steps"); steps = fit
        if step % 50 == 0: log(f"step {step}/{steps} loss {loss.item()*accum:.4f} lr {lr*f:.2e} {time.time()-t0:.0f}s")
        if step % eval_every == 0 or step == steps:
            if vt is not None:
                v = val_loss(model, vt, model.cfg["T"], dev, amp); hist.append((step, v)); log(f"  val loss {v:.4f} (ppl {math.exp(v):.1f})")
            if ckpt and main:
                torch.save({"cfg": model.cfg, "state": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                            "step": step, "hist": hist, "data": dstate}, ckpt + ".tmp"); os.replace(ckpt + ".tmp", ckpt)
    return hist, step


def cross_only(big):
    """E2D-cross healing: only off-diagonal (connector) blocks, norms and head train; experts and embeddings frozen."""
    G = big.cfg["G"]; masks = {}
    for b in big.blocks:
        for n in ("qkv", "o", "fc", "pr"):
            w = getattr(b, n).weight; masks[w] = offdiag_mask(w, G, 3 if n == "qkv" else 1).bool().to(w.device)
    big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
    def hook():
        for w, M in masks.items():
            if w.grad is not None: w.grad.masked_fill_(~M, 0)
    return hook
