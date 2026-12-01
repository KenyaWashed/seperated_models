"""Phase A: train E2D experts independently, ONE PER GPU, on disjoint FineWeb-Edu shards.
No communication between workers: run any subset of k's in any session (Kaggle 2xT4 -> 2 experts per session).

  python scripts/gpu/train_worker.py --preset gpt2s --ks 0,1 --tokens 1.5e9 --out /kaggle/working
  python scripts/gpu/train_worker.py --preset gpt2s --ks 2,3 --tokens 1.5e9 --out /kaggle/working   # another session

Re-running the same command after a session timeout resumes from the checkpoint.
"""
import argparse, os, sys, math
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PRESETS, V, GPT, batches, val_tokens, train, flops_per_token  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--preset", default="gpt2s"); p.add_argument("--ks", default="0")
p.add_argument("--tokens", type=float, default=1.5e9, help="training tokens PER expert")
p.add_argument("--bs", type=int, default=16); p.add_argument("--accum", type=int, default=2)
p.add_argument("--lr", type=float, default=1.5e-3); p.add_argument("--out", default="experts")
p.add_argument("--compile", action="store_true"); p.add_argument("--max_hours", type=float, default=None)
a = p.parse_args()
P = PRESETS[a.preset]


def run(i, ks):
    k = ks[i]; dev = f"cuda:{i % max(1, torch.cuda.device_count())}" if torch.cuda.is_available() else "cpu"
    if dev != "cpu": torch.cuda.set_device(dev)
    torch.manual_seed(1000 + k); torch.backends.cuda.matmul.allow_tf32 = True
    m = GPT(d=P["d"], L=P["L"], h=P["h"], V=V, T=P["T"]).to(dev)
    steps = int(a.tokens // (a.bs * a.accum * P["T"]))
    logf = open(f"{a.out}/expert{k}.log", "a")
    def log(s): print(f"[expert {k}] {s}", flush=True); logf.write(s + "\n"); logf.flush()
    log(f"params {m.nparams()/1e6:.1f}M  steps {steps}  tokens {a.tokens:.2e}  FLOPs/token {flops_per_token(m.cfg):.2e}")
    net = torch.compile(m) if a.compile else m
    data = lambda st: batches(a.bs, P["T"], rank=k, world=P["K"], seed=k, state=st)
    hist, done = train(m, data, steps, a.lr, f"{a.out}/expert{k}.ckpt", dev, accum=a.accum, warm=700,
                 vt=val_tokens(), eval_every=max(1, min(1000, steps // 10)), log=log, net=net, max_hours=a.max_hours)
    torch.save({"cfg": m.cfg, "state": {n: t.cpu() for n, t in m.state_dict().items()}, "hist": hist,
                "tokens": done * a.bs * a.accum * P["T"], "k": k, "preset": a.preset}, f"{a.out}/expert{k}.pt")
    log("done")
    if len(ks) > 1: sys.stdout.flush(); os._exit(0)  # streaming-data threads can keep a spawned child alive forever (e2d-experts-01 hung 6 h after "done")


if __name__ == "__main__":
    os.makedirs(a.out, exist_ok=True); ks = [int(x) for x in a.ks.split(",")]
    if len(ks) == 1: run(0, ks)
    else: mp.spawn(run, args=(ks,), nprocs=len(ks), join=True)
