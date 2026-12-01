"""Byte-level corpus construction and (optionally domain-sharded) batch sampling."""
import math, os, glob, hashlib, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
                if len(set(assign.values())) < n_shards:  # a package bigger than 1/n_shards empties a shard (K=16):
                    order = sorted(range(len(doms)), key=lambda i: (doms[i], i)); cum = 0; sel = []; hit = set()
                    for i in order:  # split at FILE level, same package order
                        g = min(int(cum / tot * n_shards), n_shards - 1); hit.add(g)
                        if g == shard: sel.append(i)
                        cum += offs[i + 1] - offs[i]
                    if len(hit) < n_shards:  # a single FILE is bigger than 1/n_shards (K=32): ALL shards become
                        cat = np.concatenate([self.tr[offs[i]:offs[i + 1]] for i in order])  # contiguous BYTE ranges
                        self.tr = cat[shard * len(cat) // n_shards:(shard + 1) * len(cat) // n_shards]; return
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
