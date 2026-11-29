"""Phase A on ONE free session (e.g. a Kaggle notebook): train expert k on shard k, save a checkpoint.
No communication with other workers is needed. Upload the .pt as a Kaggle dataset afterwards.

  python scripts/kaggle/train_worker.py --k 0 --K 4 --steps 6000 --out expert0.pt
"""
import argparse, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d import build_corpus, Data, GPT, train, evaluate

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, required=True); p.add_argument("--K", type=int, default=4)
p.add_argument("--d", type=int, default=64); p.add_argument("--L", type=int, default=4); p.add_argument("--h", type=int, default=2)
p.add_argument("--seq", type=int, default=128); p.add_argument("--bs", type=int, default=32)
p.add_argument("--steps", type=int, default=6000); p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--shard", default="domain"); p.add_argument("--data_dir", default="data")
p.add_argument("--data_glob", default="/usr/lib/python3*/**/*.py"); p.add_argument("--out", default=None)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(a.k)
build_corpus(a.data_dir, a.data_glob)
D = Data(d=a.data_dir, seq=a.seq, shard=a.k, n_shards=a.K, shard_mode=a.shard, seed=a.k)
m = GPT(d=a.d, L=a.L, h=a.h, T=a.seq).to(dev)
train(m, D, a.steps, bs=a.bs, lr=a.lr)
print("val bpb", evaluate(m, Data(d=a.data_dir, seq=a.seq).val_batches(bs=32, n=30)))
torch.save({"cfg": m.cfg, "state": {k: v.cpu() for k, v in m.state_dict().items()}}, a.out or f"expert{a.k}.pt")
