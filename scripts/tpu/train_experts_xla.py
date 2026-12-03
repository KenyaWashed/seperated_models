"""Phase A on a Kaggle TPU (torch_xla): train E2D experts one after another on the TPU, with no communication
between them. Same model, data shards and schedule as scripts/gpu/train_worker.py, so TPU experts can be merged with
GPU experts.
  python scripts/tpu/train_experts_xla.py --preset gpt2s --ks 0,1 --tokens 1.2e9 --max_hours 8 --out /kaggle/working/experts
Each process k writes expert{k}.pt (same format as the GPU script)."""
import argparse, math, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gpu"))
from common import PRESETS, V, GPT, batches, val_tokens, flops_per_token  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--preset", default="gpt2s"); p.add_argument("--ks", default="0,1")
p.add_argument("--tokens", type=float, default=1.2e9); p.add_argument("--bs", type=int, default=16)
p.add_argument("--accum", type=int, default=2); p.add_argument("--lr", type=float, default=1.5e-3)
p.add_argument("--warm", type=int, default=700); p.add_argument("--max_hours", type=float, default=8.0)
p.add_argument("--out", default="experts"); a = p.parse_args()
P = PRESETS[a.preset]


def run(index, hours):
    import torch_xla
    ks = [int(x) for x in a.ks.split(",")]
    k = ks[index]; dev = torch_xla.device(); torch.manual_seed(1000 + k)
    m = GPT(d=P["d"], L=P["L"], h=P["h"], V=V, T=P["T"]).to(dev)
    steps = int(a.tokens // (a.bs * a.accum * P["T"]))
    logf = open(f"{a.out}/expert{k}.log", "a")
    def log(s): print(f"[expert {k}] {s}", flush=True); logf.write(s + "\n"); logf.flush()
    log(f"TPU core {index}: params {m.nparams()/1e6:.1f}M steps {steps} tokens {a.tokens:.2e} FLOPs/token {flops_per_token(m.cfg):.2e}")
    ps = list(m.parameters()); decay = [q for q in ps if q.dim() >= 2]; nod = [q for q in ps if q.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0}], lr=a.lr, betas=(0.9, 0.95))
    data = batches(a.bs, P["T"], rank=k, world=P["K"], seed=k); vt = val_tokens()
    t0, step, hist = time.time(), 0, []

    def val():
        m.eval(); T = P["T"]; n = min(64, (len(vt) - 1) // T); tot = torch.zeros((), device=dev)
        with torch.no_grad():
            for i in range(0, n, 8):
                idx = range(i, min(i + 8, n))
                x = torch.stack([vt[j * T:(j + 1) * T] for j in idx]).to(dev); y = torch.stack([vt[j * T + 1:(j + 1) * T + 1] for j in idx]).to(dev)
                tot = tot + m(x, y) * len(idx)
        m.train(); return (tot / n).item()

    while step < steps:
        f = step / a.warm if step < a.warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (step - a.warm) / max(1, steps - a.warm)))
        for g in opt.param_groups: g["lr"] = a.lr * f
        for _ in range(a.accum):
            x, y, _ = next(data); loss = m(x.to(dev), y.to(dev)) / a.accum; loss.backward()
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); opt.zero_grad(set_to_none=True); torch_xla.sync(); step += 1
        if step == 50: t50 = time.time()  # steps 1-50 include the XLA compile: measure speed on steps 50-250 instead
        if step == 250:
            per = (time.time() - t50) / 200; fit = int((hours * 3600 - (time.time() - t0)) / per) + step
            if fit < steps: log(f"time budget: {per:.3f}s/step -> capping {steps} -> {fit} steps"); steps = fit
        if step % 200 == 0: log(f"step {step}/{steps} loss {loss.item()*a.accum:.4f} lr {a.lr*f:.2e} {time.time()-t0:.0f}s")
        if step % 2000 == 0 or step == steps:
            v = val(); hist.append((step, v)); log(f"  val loss {v:.4f} (ppl {math.exp(v):.1f})")
    state = {n: t.detach().cpu() for n, t in m.state_dict().items()}
    torch.save({"cfg": m.cfg, "state": state, "hist": hist, "tokens": step * a.bs * a.accum * P["T"], "k": k,
                "preset": a.preset, "device": "tpu"}, f"{a.out}/expert{k}.pt")
    log("done"); sys.stdout.flush()


if __name__ == "__main__":
    # Kaggle's TPU VM rejects xmp.spawn ("Expected 8 worker addresses, got 1"), while a single process works (e2d-tpuprobe).
    # So the experts are trained ONE AFTER ANOTHER in one process, splitting the time budget; still no communication.
    os.makedirs(a.out, exist_ok=True); ks = [int(x) for x in a.ks.split(",")]
    for i, k in enumerate(ks):
        if os.path.exists(f"{a.out}/expert{k}.pt"): continue
        run(i, a.max_hours / len(ks))
    sys.stdout.flush(); os._exit(0)  # do not wait for streaming-data threads
