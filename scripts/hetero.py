"""Stage 31: HETEROGENEOUS arrangement -- a wide generalist hub + narrow domain-specialist spokes.
Equal phase-A compute and equal merged width (256) to the uniform 4 x d64 E2D of results/s1_domain:
  hub   d=128 (h=4) on ALL data, 1125 steps      (128^2 * 0.75 = 12288)
  spokes 4 x d=32 (h=1) on domain shards, 1500 steps (4 * 32^2 = 4096)   -> total 16384 = 4 * 64^2
The merged model is exact (= ensemble at init). Experts are frozen; connectors follow the arrangement.
  python scripts/hetero.py"""
import json, os, sys, time
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from e2d import Data, GPT, train, evaluate, merge_hetero, topo_mask_sizes

OUT = "results/s31_hetero"; os.makedirs(OUT, exist_ok=True); K, T, H = 4, 1500, 600
logf = open(f"{OUT}/log.txt", "a")
def log(s): print(s, flush=True); logf.write(s + "\n"); logf.flush()


def worker(k):
    torch.set_num_threads(1); torch.manual_seed(500 + k)
    if k == K:  # hub
        m, D, steps = GPT(d=128, h=4, L=4, T=128), Data(d="data", seq=128, seed=99), int(T * 0.75)
    else:
        m, D, steps = GPT(d=32, h=1, L=4, T=128), Data(d="data", seq=128, shard=k, n_shards=K, shard_mode="domain", seed=k), T
    train(m, D, steps, bs=32, lr=3e-3); torch.save(m.state_dict(), f"{OUT}/expert{k}.pt")


def load(k):
    m = GPT(d=128, h=4, L=4, T=128) if k == K else GPT(d=32, h=1, L=4, T=128); m.load_state_dict(torch.load(f"{OUT}/expert{k}.pt")); return m


if __name__ == "__main__":
    todo = [k for k in range(K + 1) if not os.path.exists(f"{OUT}/expert{k}.pt")]
    if todo:
        t = time.time(); ps = [mp.Process(target=worker, args=(k,)) for k in todo]
        [p.start() for p in ps]; [p.join() for p in ps]; log(f"phase A {time.time()-t:.0f}s")
    torch.set_num_threads(4)
    D = Data(d="data", seq=128, seed=7); vb = D.val_batches(bs=32, n=30)
    res = json.load(open(f"{OUT}/res.json")) if os.path.exists(f"{OUT}/res.json") else {}
    E = [load(K)] + [load(k) for k in range(K)]  # group 0 = hub, groups 1..4 = spokes
    res["experts"] = [evaluate(m, vb) for m in E]; log(f"hub {res['experts'][0]:.3f} spokes {res['experts'][1:]}")
    G = K + 1; hub_in = lambda: [[0] * G for _ in range(G)]
    A = {}
    A["none"] = hub_in()
    A["all"] = [[int(i != j) for j in range(G)] for i in range(G)]
    A["star"] = hub_in()
    for i in range(1, G): A["star"][0][i] = A["star"][i][0] = 1
    A["spokes_read_hub"] = hub_in()
    for i in range(1, G): A["spokes_read_hub"][i][0] = 1
    A["hub_reads_spokes"] = hub_in()
    for i in range(1, G): A["hub_reads_spokes"][0][i] = 1
    A["spoke_ring+star"] = [r[:] for r in A["star"]]
    for i in range(1, G): j = 1 + (i % K); A["spoke_ring+star"][i][j] = A["spoke_ring+star"][j][i] = 1
    sz = [m.cfg["d"] for m in E]
    if "ens" not in res: res["ens"] = evaluate(merge_hetero(E), vb); log(f"ens (= merged at init) {res['ens']:.4f}")
    for name, adj in A.items():
        if name in res: continue
        big = merge_hetero(E); torch.manual_seed(7); masks = {}
        for b in big.blocks:
            for n, (ins, outs, ch) in {"qkv": (sz, sz, 3), "o": (sz, sz, 1), "fc": (sz, [4 * x for x in sz], 1),
                                       "pr": ([4 * x for x in sz], sz, 1)}.items():
                w = getattr(b, n).weight; masks[w] = topo_mask_sizes(w, adj, ins, outs, ch)
        big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
        def hook():
            for w, M in masks.items():
                if w.grad is not None: w.grad.masked_fill_(~M, 0)
        t = time.time()
        res[name] = train(big, D, H, bs=32, lr=1e-3, warm=20, vb=vb, eval_every=H // 5, grad_hook=hook,
                          params=[q for q in big.parameters() if q.requires_grad], log=log)
        res[name + "_connector_params"] = int(sum(M.sum().item() for M in masks.values()))
        log(f"{name}: {res[name][-1]} conn {res[name + '_connector_params']/1e6:.2f}M ({time.time()-t:.0f}s)")
        json.dump(res, open(f"{OUT}/res.json", "w"), indent=1)
    log("HETERO_DONE")
