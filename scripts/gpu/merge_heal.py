"""Phase B: exact E2D merge of the K experts + healing.  Also trains the equal-FLOP DENSE baseline (--mode dense).
Single GPU:  python scripts/gpu/merge_heal.py --experts "experts/expert*.pt" --mode cross --tokens 5e8
2 GPUs (DDP): torchrun --nproc_per_node 2 scripts/gpu/merge_heal.py --experts ... --mode cross --tokens 5e8
Dense:       ... --mode dense --preset gpt2s --tokens <printed equal-FLOP budget>
"""
import argparse, glob, os, sys, math
import torch, torch.distributed as dist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PRESETS, V, GPT, merge_width, batches, val_tokens, val_loss, amp_ctx, train, cross_only, flops_per_token  # noqa

p = argparse.ArgumentParser()
p.add_argument("--experts", default="experts/expert*.pt"); p.add_argument("--mode", default="cross", choices=["cross", "full", "dense"])
p.add_argument("--preset", default="gpt2s"); p.add_argument("--tokens", type=float, default=5e8)
p.add_argument("--bs", type=int, default=8); p.add_argument("--accum", type=int, default=8)
p.add_argument("--lr", type=float, default=None); p.add_argument("--out", default="merged")
p.add_argument("--max_hours", type=float, default=None)
p.add_argument("--match_experts", default=None, help="dense mode: set --tokens to the equal-FLOP budget of these experts + --heal_tokens")
p.add_argument("--heal_tokens", type=float, default=4e8)
a = p.parse_args()

ddp = "LOCAL_RANK" in os.environ
if ddp:
    dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"])); dev = f"cuda:{os.environ['LOCAL_RANK']}"
else:
    rank, world = 0, 1; dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
logf = open(f"{a.out}/{a.mode}.log", "a") if rank == 0 else None
def log(s):
    if rank == 0: print(s, flush=True); logf.write(s + "\n"); logf.flush()

if a.mode == "dense":
    P = PRESETS[a.preset]; torch.manual_seed(0)
    model = GPT(G=1, d=P["K"] * P["d"], L=P["L"], h=P["K"] * P["h"], V=V, T=P["T"]); hook = None
    lr = a.lr or 6e-4
    if a.match_experts:  # equal total FLOPs: experts' (measured) tokens + heal tokens, converted to dense tokens
        E = [torch.load(f, map_location="cpu") for f in sorted(glob.glob(a.match_experts, recursive=True), key=os.path.basename)]
        fA = sum(e["tokens"] * flops_per_token(e["cfg"]) for e in E)
        a.tokens = (fA + a.heal_tokens * flops_per_token(model.cfg)) / flops_per_token(model.cfg)
        log(f"dense equal-FLOP budget: {a.tokens:.3e} tokens")
else:
    F_ = sorted(glob.glob(a.experts, recursive=True), key=os.path.basename); print("experts:", F_, flush=True)
    E = [torch.load(f, map_location="cpu") for f in F_]
    smalls = []
    for e in E:
        m = GPT(**e["cfg"]); m.load_state_dict(e["state"]); smalls.append(m)
    model = merge_width(smalls); lr = a.lr or 1e-3  # healing LR (robust in the paper's sweep)
    tok_A = sum(e.get("tokens", 0) for e in E); fA = sum(e.get("tokens", 0) * flops_per_token(e["cfg"]) for e in E)
    log(f"merged {len(E)} experts -> {model.nparams()/1e6:.1f}M params; phase-A tokens {tok_A:.2e}")
    fB = a.tokens * flops_per_token(model.cfg)
    log(f"equal-FLOP dense budget = {(fA + fB) / flops_per_token(model.cfg):.3e} tokens (use with --mode dense)")
model = model.to(dev)
hook = cross_only(model) if a.mode == "cross" else None
vt = val_tokens(); amp, _ = amp_ctx(dev)
if a.mode != "dense": log(f"val loss at merge (= logit ensemble): {val_loss(model, vt, model.cfg['T'], dev, amp):.4f}")
net = torch.nn.parallel.DistributedDataParallel(model, device_ids=[int(os.environ['LOCAL_RANK'])]) if ddp else None
steps = int(a.tokens // (a.bs * a.accum * model.cfg["T"] * world))
log(f"mode {a.mode}: {steps} steps x {a.bs*a.accum*world} seqs, lr {lr}")
data = lambda st: batches(a.bs, model.cfg["T"], rank=rank, world=world, seed=4242 + rank, state=st)
hist, done = train(model, data, steps, lr, f"{a.out}/{a.mode}.ckpt", dev, accum=a.accum, warm=200 if a.mode != "dense" else 700,
             grad_hook=hook, vt=vt, eval_every=max(1, min(500, steps // 10)), log=log, net=net, main=rank == 0, max_hours=a.max_hours)
if rank == 0:
    torch.save({"cfg": model.cfg, "state": {n: t.cpu() for n, t in model.state_dict().items()}, "hist": hist,
                "mode": a.mode, "tokens": done * a.bs * a.accum * model.cfg["T"] * world}, f"{a.out}/{a.mode}.pt")
    log("done")
if ddp: dist.destroy_process_group()
