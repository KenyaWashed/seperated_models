"""Phase B on one session: exact E2D merge of K expert checkpoints, then heal.

  python scripts/kaggle/merge_and_heal.py --experts expert*.pt --steps 2400 --mode full --out e2d.pt
"""
import argparse, glob, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d import Data, GPT, merge_width, offdiag_mask, train, evaluate

p = argparse.ArgumentParser()
p.add_argument("--experts", nargs="+", required=True); p.add_argument("--steps", type=int, default=600)
p.add_argument("--mode", choices=["full", "cross"], default="full"); p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--bs", type=int, default=32); p.add_argument("--data_dir", default="data"); p.add_argument("--out", default="e2d.pt")
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
files = sorted(f for g in a.experts for f in glob.glob(g))
S = []
for f in files:
    ck = torch.load(f, map_location="cpu"); m = GPT(**ck["cfg"]); m.load_state_dict(ck["state"]); S.append(m)
big = merge_width(S).to(dev); K = len(S)
D = Data(d=a.data_dir, seq=S[0].cfg["T"]); vb = D.val_batches(bs=32, n=30)
print(f"merged {K} experts -> {big.nparams()/1e6:.2f}M params; ensemble bpb {evaluate(big, vb):.4f}")
hook, params = None, None
if a.mode == "cross":
    masks = {getattr(b, n).weight: offdiag_mask(getattr(b, n).weight, K, 3 if n == "qkv" else 1).to(dev)
             for b in big.blocks for n in ("qkv", "o", "fc", "pr")}
    big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
    def hook():
        for w, M in masks.items():
            if w.grad is not None: w.grad.mul_(M)
    params = [q for q in big.parameters() if q.requires_grad]
train(big, D, a.steps, bs=a.bs, lr=a.lr, warm=20, vb=vb, eval_every=max(1, a.steps // 5), grad_hook=hook, params=params, log=print)
torch.save({"cfg": big.cfg, "state": {k: v.cpu() for k, v in big.state_dict().items()}}, a.out)
