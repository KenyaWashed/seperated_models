"""Stage experiments. Usage: python exp/run.py --name s1 [--K 4 --d 64 --L 4 --T 1500 --H 500 ...]
Phase A (parallel, independent "Kaggle workers"): train K small GPTs on disjoint shards.
Phase B: compose them with several methods and heal; compare with dense baselines.
"""
import random, argparse, json, os, sys, time, math, copy
import torch, torch.multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e2d import *
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--name", default="s1"); p.add_argument("--K", type=int, default=4)
p.add_argument("--d", type=int, default=64); p.add_argument("--L", type=int, default=4)
p.add_argument("--h", type=int, default=2); p.add_argument("--seq", type=int, default=128)
p.add_argument("--bs", type=int, default=32); p.add_argument("--T", type=int, default=1500)
p.add_argument("--H", type=int, default=500); p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--hlr", type=float, default=1e-3); p.add_argument("--shard", default="domain")
p.add_argument("--methods", default="ens,heal_full,heal_cross,dense_H,dense_flop,dense_G")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--H1", type=int, default=600); p.add_argument("--H2", type=int, default=300)
p.add_argument("--data_dir", default="data"); p.add_argument("--data_glob", default="/usr/lib/python3.13/**/*.py")
p.add_argument("--save", action="store_true")
p.add_argument("--generalist", type=int, default=0, help="experts 0..g-1 train on ALL data, the rest on K-g domain shards (role study)")
p.add_argument("--swap", action="store_true", help="hot-swap test: replace expert 0 by an independently trained one (other seed), no re-healing")
p.add_argument("--miss", action="store_true", help="also report val bpb with one expert missing (avg over experts)")
p.add_argument("--boost", action="store_true", help="SEQUENTIAL experts (boosting): expert k trains on its shard through the loss of the running logit-mean ensemble of experts 0..k")
p.add_argument("--same_init", action="store_true", help="all workers start from the same random init (zero-cost 'inheritance')")
p.add_argument("--freeze_emb", action="store_true", help="control for --shared_io: freeze each expert's OWN random embedding (not shared)")
p.add_argument("--emb_std", type=float, default=0.0, help="re-init the experts' token embedding with this std (0 = default 0.02)")
p.add_argument("--freeze_head", action="store_true", help="freeze each expert's head at a random init of std d^-1/2 (fixed OUTPUT interface)")
p.add_argument("--orth_io", action="store_true", help="frozen IO whose embeddings (and heads, with --freeze_head) are JOINTLY orthogonal across experts: the merged interface has no redundant directions")
p.add_argument("--outer_lr", type=float, default=1.0, help="DiLoCo-style outer optimizer for --sync: the averaged worker update (global - mean) is applied with this lr and Nesterov momentum --outer_mom (1.0 / 0 = plain averaging). First round = plain average (workers may start from different inits)")
p.add_argument("--outer_mom", type=float, default=0.0)
p.add_argument("--sync", type=int, default=0, help="COMMUNICATION during phase A: R rounds; at each round boundary every expert replaces its NON-FFN weights (attention, norms, head; not fc/pr) by the average over experts (file barrier). FFNs stay private, optimizer state kept (local-SGD style). R=0: independent (BTX)")
p.add_argument("--tether", type=float, default=0.0, help="each phase-A step, pull every NON-MLP weight towards the (shared) init: p <- p + tether*(p0 - p). Keeps attention/norms averageable for BTX while FFNs specialise; needs no communication")
p.add_argument("--shared_io", action="store_true", help="same_init + FREEZE the shared token embedding in phase A: experts speak one residual 'language'")
p.add_argument("--snap", action="store_true", help="snapshot E2D: add each worker's T/2 checkpoint as an extra member")
p.add_argument("--codist", type=int, default=1, help="phase A in R rounds with co-distillation from the previous round's exact merge"); p.add_argument("--codist_w", type=float, default=1.0)
p.add_argument("--seed_steps", type=int, default=0, help="Branch-E2D: shared seed model trained this many steps on all data before branching")
a = p.parse_args()
OUT = f"results/{a.name}"; os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log.txt", "a")
def log(s): print(s); logf.write(s + "\n"); logf.flush()


def worker(k, rnd=0):
    torch.set_num_threads(4 if a.boost else 1); torch.manual_seed(1000 * a.seed + k + 7919 * rnd)
    if a.codist > 1: return codist_worker(k, rnd)
    if k < a.generalist: D = Data(d=a.data_dir, seq=a.seq, shard=0, n_shards=1, shard_mode=a.shard, seed=k)
    elif a.generalist: D = Data(d=a.data_dir, seq=a.seq, shard=k - a.generalist, n_shards=a.K - a.generalist, shard_mode=a.shard, seed=k)
    else: D = Data(d=a.data_dir, seq=a.seq, shard=k, n_shards=1 if a.shard == "all" else a.K, shard_mode=a.shard, seed=k)
    if a.shared_io: a.same_init = True
    if a.same_init: torch.manual_seed(1000 * a.seed + 4242)  # SHARED INIT: every worker starts from the same random weights
    m = GPT(d=a.d, L=a.L, h=a.h, T=a.seq)
    if a.same_init: torch.manual_seed(1000 * a.seed + k)  # ... but sees its own data order
    if a.seed_steps: m.load_state_dict(torch.load(f"{OUT}/seed.pt"))
    if a.emb_std: torch.nn.init.normal_(m.emb.weight, std=a.emb_std)
    if a.freeze_head:  # with same_init the frozen head is SHARED by all experts, otherwise private
        g_ = torch.Generator().manual_seed(1000 * a.seed + (4243 if a.same_init else 5000 + k))
        with torch.no_grad(): m.head.weight.copy_(torch.randn(m.head.weight.shape, generator=g_) * a.d ** -0.5)
        m.head.weight.requires_grad_(False)
    if a.orth_io:  # one V x (K d) orthonormal frame, expert k takes columns k*d:(k+1)*d (requires K d <= V)
        g_ = torch.Generator().manual_seed(1000 * a.seed + 31337)
        for W_, sd_ in ((m.emb.weight, a.emb_std or 0.02), (m.head.weight, a.d ** -0.5)):
            Q_, _ = torch.linalg.qr(torch.randn(W_.shape[0], a.K * a.d, generator=g_))
            with torch.no_grad(): W_.copy_(Q_[:, k * a.d:(k + 1) * a.d] * sd_ * W_.shape[0] ** 0.5)
        a.freeze_emb = True
    if a.shared_io or a.freeze_emb: [q_.requires_grad_(False) for q_ in (m.emb.weight,)]  # common, frozen input coordinate system (a frozen random head cannot train: v1 smalls 7.1 bpb)
    if a.boost and k > 0:  # experts 0..k-1 are frozen; only the new expert learns what the running ensemble misses
        prev = load_smalls(k)
        for q in prev: q.eval(); [p_.requires_grad_(False) for p_ in q.parameters()]
        class Boost(torch.nn.Module):
            def __init__(s_): super().__init__(); s_.m = m
            def forward(s_, x, y=None):
                with torch.no_grad(): base = sum(q(x) for q in prev)
                lg = (base + s_.m(x)) / (k + 1)
                return lg if y is None else F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1))
        train(Boost(), D, a.T, bs=a.bs, lr=a.lr, warm=50, params=list(m.parameters()))
    else:
        tp = [(q_, q_.detach().clone()) for n_, q_ in m.named_parameters() if q_.requires_grad and ".fc." not in n_ and ".pr." not in n_] if a.tether else []
        OUTER = {}  # DiLoCo outer state per shared parameter: [global weights, momentum]
        def on_step(st):
            with torch.no_grad():
                for q_, q0 in tp: q_.lerp_(q0, a.tether)
            if a.snap and st + 1 == a.T // 2: torch.save(m.state_dict(), f"{OUT}/small{k}_mid.pt")
            if a.sync and (st + 1) % (a.T // a.sync) == 0 and st + 1 < a.T:  # sync round: average shared (non-FFN) weights
                r_ = (st + 1) // (a.T // a.sync); fn = f"{OUT}/sync{k}_r{r_}.pt"
                torch.save({n_: q_.detach() for n_, q_ in m.named_parameters() if ".fc." not in n_ and ".pr." not in n_}, fn + ".tmp"); os.replace(fn + ".tmp", fn)
                fs = [f"{OUT}/sync{j}_r{r_}.pt" for j in range(a.K)]
                while not all(os.path.exists(x_) for x_ in fs): time.sleep(0.2)
                time.sleep(0.5); sd_ = [torch.load(x_) for x_ in fs]
                with torch.no_grad():
                    for n_, q_ in m.named_parameters():
                        if n_ not in sd_[0]: continue
                        avg_ = sum(d_[n_] for d_ in sd_) / a.K
                        if (a.outer_lr == 1.0 and a.outer_mom == 0) or n_ not in OUTER:  # plain average (and DiLoCo round 1)
                            OUTER[n_] = [avg_.clone(), torch.zeros_like(avg_)]; q_.copy_(avg_); continue
                        g_, mo_ = OUTER[n_]; dl_ = g_ - avg_  # outer gradient (identical in every worker)
                        mo_.mul_(a.outer_mom).add_(dl_); g_.sub_(a.outer_lr * (dl_ + a.outer_mom * mo_)); q_.copy_(g_)
        train(m, D, a.T, bs=a.bs, lr=a.lr, warm=0 if a.seed_steps else 50, on_step=on_step if (a.snap or a.tether or a.sync) else None)
    torch.save(m.state_dict(), f"{OUT}/small{k}.pt")


def codist_worker(k, rnd):
    """CO-DISTILLATION ROUNDS (federated E2D): phase A is split into R rounds of T/R steps. Experts still train
    independently and in parallel; between rounds they only exchange WEIGHTS. In round r > 0 each expert trains on its own
    shard with CE + lambda * KL(ensemble_{r-1} || expert), where the teacher is the previous round's exact merge (logit
    average). lambda = 0 isolates the effect of the restarted schedule."""
    D = Data(d=a.data_dir, seq=a.seq, shard=k, n_shards=a.K, shard_mode=a.shard, seed=k + 100 * rnd)
    m = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); steps = a.T // a.codist
    if rnd == 0: train(m, D, steps, bs=a.bs, lr=a.lr, warm=50)
    else:
        m.load_state_dict(torch.load(f"{OUT}/small{k}_r{rnd - 1}.pt"))
        prev = []
        for j in range(a.K):
            q = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); q.load_state_dict(torch.load(f"{OUT}/small{j}_r{rnd - 1}.pt")); q.eval()
            [p_.requires_grad_(False) for p_ in q.parameters()]; prev.append(q)
        class CoD(torch.nn.Module):
            def __init__(s_): super().__init__(); s_.m = m
            def forward(s_, x, y=None):
                lg = s_.m(x)
                if y is None: return lg
                loss = F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1))
                if a.codist_w > 0:
                    with torch.no_grad(): t = F.log_softmax(sum(q(x) for q in prev) / len(prev), -1).view(-1, lg.size(-1))
                    loss = loss + a.codist_w * F.kl_div(F.log_softmax(lg, -1).view(-1, lg.size(-1)), t, log_target=True, reduction="batchmean")
                return loss
        train(CoD(), D, steps, bs=a.bs, lr=a.lr, warm=10, params=list(m.parameters()))
    torch.save(m.state_dict(), f"{OUT}/small{k}_r{rnd}.pt")
    if rnd == a.codist - 1: torch.save(m.state_dict(), f"{OUT}/small{k}.pt")


def expert_dropout(big, K, d, p=0.5):
    """DENOISING composition: while training, with prob p zero one random expert's residual stream at the input of
    block 0 (that expert is 'missing'), so the connectors learn to cope without it. Returns the hook handle."""
    def pre(mod, args):
        if not mod.training or torch.rand(()) > p: return None
        x = args[0].clone(); j = int(torch.randint(K, ())); x[..., j * d:(j + 1) * d] = 0; return (x,)
    return big.blocks[0].register_forward_pre_hook(pre)


@torch.no_grad()
def miss_one(big, K, d, vb):
    """Mean val bpb when one expert is removed (its stream zeroed at block 0), averaged over which expert is missing."""
    out = []
    for j in range(K):
        def pre(mod, args, j=j):
            x = args[0].clone(); x[..., j * d:(j + 1) * d] = 0; return (x,)
        h = big.blocks[0].register_forward_pre_hook(pre); big.eval(); out.append(evaluate(big, vb)); h.remove()
    return sum(out) / K


def replacement_expert():
    """Expert 0's replacement: same shard and budget, different seed (cached)."""
    fn = f"{OUT}/swap0.pt"; m = GPT(d=a.d, L=a.L, h=a.h, T=a.seq)
    if os.path.exists(fn): m.load_state_dict(torch.load(fn)); return m
    torch.manual_seed(1000 * a.seed + 99991)
    D0 = Data(d=a.data_dir, seq=a.seq, shard=0, n_shards=1 if a.shard == "all" else a.K, shard_mode=a.shard, seed=99991)
    train(m, D0, a.T, bs=a.bs, lr=a.lr, warm=50); torch.save(m.state_dict(), fn); return m


def finetuned_expert(S0):
    """Aligned replacement: the OLD expert 0 trained further on its shard (other data order) for T/2 steps (cached)."""
    fn = f"{OUT}/swapft0.pt"; m = copy.deepcopy(S0)
    if os.path.exists(fn): m.load_state_dict(torch.load(fn)); return m
    torch.manual_seed(1000 * a.seed + 77777)
    D0 = Data(d=a.data_dir, seq=a.seq, shard=0, n_shards=1 if a.shard == "all" else a.K, shard_mode=a.shard, seed=77777)
    train(m, D0, a.T // 2, bs=a.bs, lr=a.lr / 3, warm=20); torch.save(m.state_dict(), fn); return m


def swap_tests(meth, big, hook, ps):
    """Hot-swap variants: aligned (fine-tuned) replacement, and an independent replacement + short connector re-heal."""
    bf = copy.deepcopy(big); insert_expert(bf, finetuned_expert(S[0]), 0, a.K); res[meth + "_swapft"] = evaluate(bf, vb)
    insert_expert(big, replacement_expert(), 0, a.K)  # in place: the last thing done with this model
    train(big, D, max(1, a.H // 10), bs=a.bs, lr=a.hlr, warm=5, grad_hook=hook, params=ps)
    res[meth + "_swaprh"] = evaluate(big, vb)


def cross_only(big, G):
    """Freeze everything except cross-group blocks (at granularity G), norms and head."""
    masks = {}
    for b in big.blocks:
        for n in ("qkv", "o", "fc", "pr"):
            w = getattr(b, n).weight; masks[w] = offdiag_mask(w, G, 3 if n == "qkv" else 1)
    big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
    def hook():
        for w, M in masks.items():
            if w.grad is not None: w.grad.mul_(M)
    return hook, [q for q in big.parameters() if q.requires_grad]


def load_smalls(n=None):
    ms = []
    for k in range(a.K if n is None else n):
        m = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); m.load_state_dict(torch.load(f"{OUT}/small{k}.pt")); ms.append(m)
    return ms


if __name__ == "__main__":
    build_corpus(a.data_dir, a.data_glob)
    log(f"=== {time.ctime()} args {vars(a)}")
    if not all(os.path.exists(f"{OUT}/small{k}.pt") for k in range(a.K)):
        t = time.time()
        if a.seed_steps and not os.path.exists(f"{OUT}/seed.pt"):
            torch.set_num_threads(4); torch.manual_seed(a.seed + 77)
            sm_ = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); train(sm_, Data(d=a.data_dir, seq=a.seq, seed=77), a.seed_steps, bs=a.bs, lr=a.lr)
            torch.save(sm_.state_dict(), f"{OUT}/seed.pt"); log(f"seed model trained {time.time()-t:.0f}s")
        if a.boost:  # sequential: expert k needs experts 0..k-1 (no parallelism; costs k extra forwards per step)
            for k in range(a.K):
                if not os.path.exists(f"{OUT}/small{k}.pt"): q = mp.Process(target=worker, args=(k,)); q.start(); q.join()
        else:
            for rnd in range(max(1, a.codist)):  # co-distillation rounds (1 round = the standard independent phase A)
                ps = [mp.Process(target=worker, args=(k, rnd)) for k in range(a.K)]
                [q.start() for q in ps]; [q.join() for q in ps]
        log(f"phase A done {time.time()-t:.0f}s")
    torch.set_num_threads(4)
    D = Data(d=a.data_dir, seq=a.seq, seed=a.seed + 7); vb = D.val_batches(bs=32, n=30)
    res = json.load(open(f"{OUT}/res.json")) if os.path.exists(f"{OUT}/res.json") else {}
    def save(): json.dump(res, open(f"{OUT}/res.json", "w"), indent=1)
    S = load_smalls()
    if a.snap:  # SNAPSHOT E2D: each worker's mid-training checkpoint is a free extra member (no extra phase-A FLOPs).
        # Members are interleaved [final_0, mid_0, final_1, mid_1, ...] so that 'hier' pairs = the two snapshots of one worker
        Mid = []
        for k in range(a.K):
            q = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); q.load_state_dict(torch.load(f"{OUT}/small{k}_mid.pt")); Mid.append(q)
        res["ens4_final"] = evaluate(merge_width(S), vb); res["ens4_mid"] = evaluate(merge_width(Mid), vb)
        res["mid_each"] = [evaluate(q, vb) for q in Mid]
        S = [x for pair in zip(S, Mid) for x in pair]; a.K = 2 * a.K
    ps_small = S[0].nparams()
    res["small_each"] = [evaluate(m, vb) for m in S]; res["params_small"] = ps_small
    log(f"smalls {res['small_each']}")
    c_s = 12 * a.L * a.d ** 2; c_b = 12 * a.L * (a.K * a.d) ** 2  # approx per-token FLOP ratio
    ev = max(1, a.H // 5)
    for meth in a.methods.split(","):
        if meth in res: continue
        t = time.time(); torch.manual_seed(a.seed)
        if meth == "ens":
            res[meth] = evaluate(lambda x: sum(m(x) for m in S) / a.K, vb)
            if a.swap:
                F0 = finetuned_expert(S[0]); res["ens_swapft"] = evaluate(lambda x: (F0(x) + sum(m(x) for m in S[1:])) / a.K, vb)
                R0 = replacement_expert(); res["ens_swap0"] = evaluate(lambda x: (R0(x) + sum(m(x) for m in S[1:])) / a.K, vb)
            if a.miss: res["ens_miss1"] = sum(evaluate(lambda x, j=j: sum(m(x) for i, m in enumerate(S) if i != j) / (a.K - 1), vb) for j in range(a.K)) / a.K
            res["ens_prob"] = evaluate(lambda x: torch.log(sum(F.softmax(m(x), -1) for m in S) / a.K), vb)
        elif meth.startswith("heal"):
            mb, _, hopt = meth.partition("@"); hl_ = float(hopt[3:]) if hopt.startswith("hlr") else a.hlr
            big = merge_width(S); res["params_big"] = big.nparams()
            if hopt.startswith("loop"): big.set_loops(int(hopt[4:]))  # e.g. heal_cross@loop2: width merge + depth recurrence
            res[meth + "_init"] = evaluate(big, vb)
            hook, params = None, None
            if mb in ("heal_cross", "heal_diag"):  # freeze experts: only off-diagonal blocks (+norms, head) learn
                masks = {}
                for b in big.blocks:
                    for lin, ch in ((b.qkv, 3), (b.o, 1), (b.fc, 4 if False else 1), (b.pr, 1)):
                        M = offdiag_mask(lin.weight, a.K, 3 if lin is b.qkv else 1)
                        masks[lin.weight] = M if mb == "heal_cross" else 1 - M
                if mb == "heal_cross": big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
                def hook():
                    for w, M in masks.items():
                        if w.grad is not None: w.grad.mul_(M)
                params = [q for q in big.parameters() if q.requires_grad]
            if mb.startswith("heal_lr"):  # e.g. heal_lr16
                params = add_lowrank(big, int(mb[7:]))
                res[meth + "_trainable"] = sum(q.numel() for q in params)
            if mb.startswith("heal_dlr"):  # trainable block-diag experts + rank-r dense connectors
                masks = {}
                for b in big.blocks:
                    for n in ("qkv", "o", "fc", "pr"):
                        w = getattr(b, n).weight
                        masks[w] = 1 - offdiag_mask(w, a.K, 3 if n == "qkv" else 1)
                add_lowrank(big, int(mb[8:]))
                for w in masks: w.requires_grad_(True)
                big.emb.weight.requires_grad_(True); big.pos.requires_grad_(True)
                def hook():
                    for w, M in masks.items():
                        if w.grad is not None: w.grad.mul_(M)
                params = [q for q in big.parameters() if q.requires_grad]
            res[meth] = train(big, D, a.H, bs=a.bs, lr=hl_, warm=20, vb=vb, eval_every=ev,
                              grad_hook=hook, params=params, log=log)
        elif meth in ("route", "stack"):  # non-width arrangements of the same frozen experts
            from e2d.compose import Router, Stack
            big = (Router if meth == "route" else Stack)(load_smalls()); torch.manual_seed(a.seed + 7)
            res[meth + "_init"] = evaluate(big, vb)
            res[meth + "_trainable"] = sum(q.numel() for q in big.parameters() if q.requires_grad)
            res[meth] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev,
                              params=[q for q in big.parameters() if q.requires_grad], log=log)
        elif meth.startswith("topo_learn"):  # LEARNED topology: group-lasso on connector blocks, keep top-m edges, re-heal
            lam = float(meth.split("@")[1]) if "@" in meth else 1e-3
            big = merge_width(S); torch.manual_seed(a.seed + 7); G = a.K
            blocks = []  # (weight, rows, cols, (i, j), layer)
            per_layer = meth.startswith("topo_learnL")
            for li, b in enumerate(big.blocks):
                for n in ("qkv", "o", "fc", "pr"):
                    w = getattr(b, n).weight; ch = 3 if n == "qkv" else 1; do, di = w.shape[0] // (G * ch), w.shape[1] // G
                    for c in range(ch):
                        for i in range(G):
                            for j in range(G):
                                if i != j: blocks.append((w, slice(c * G * do + i * do, c * G * do + (i + 1) * do), slice(j * di, (j + 1) * di), (i, j), li))
            masks = {w: offdiag_mask(w, G, 3 if w.shape[0] == 3 * w.shape[1] else 1).bool() for w, *_ in blocks}
            big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
            def hook():
                for w, M in masks.items():
                    if w.grad is not None: w.grad.masked_fill_(~M, 0)
                with torch.no_grad():
                    for w, r, c, *_ in blocks:  # group-lasso subgradient lam * W_b / ||W_b||
                        Wb = w[r, c]; nb = Wb.norm()
                        if nb > 0: w.grad[r, c] += lam * Wb / nb
            nL = len(big.blocks); kind = meth[10:11] if meth[10:11] in "LRBA" else ""  # L per layer, R in-degree, B balanced, A anti-balanced
            prev = f"topo_learn@{lam:g}_score" if f"topo_learn@{lam:g}_score" in res else ("topo_learn@1e-3_score" if lam == 1e-3 and "topo_learn@1e-3_score" in res else None)
            if prev and kind in "RBA" and kind:  # reuse the group-lasso block norms of the plain learned run
                score = res[prev]; log(f"reusing block scores of {prev}")
                if not isinstance(score[0][0], list): score = [score]  # older runs stored the layer-summed 8x8 scores
            else:
                res[meth + "_dense"] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev, grad_hook=hook,
                                             params=[q for q in big.parameters() if q.requires_grad], log=log)
                score = [[[0.0] * G for _ in range(G)] for _ in range(nL)]
                with torch.no_grad():
                    for w, r, c, (i, j), li in blocks: score[li][i][j] += w[r, c].pow(2).sum().item()
            m_ = sum(map(sum, topology("ring", G)))
            def top_adj(sc):
                top = sorted(((sc[i][j], i, j) for i in range(G) for j in range(G) if i != j), reverse=True)[:m_]
                A_ = [[0] * G for _ in range(G)]
                for _, i, j in top: A_[i][j] = 1
                return A_
            def row_adj(sc, dg):  # every expert reads its dg highest-scoring others (in-degree regular)
                A_ = [[0] * G for _ in range(G)]
                for i in range(G):
                    for j in sorted((j for j in range(G) if j != i), key=lambda j: -sc[i][j])[:dg]: A_[i][j] = 1
                return A_
            def bal_adj(sc, dg, sgn=1):  # in = out = dg; local search over degree-preserving edge swaps, random restarts
                best, bv = None, None
                for s_ in range(20):
                    A_ = topology(f"reg{s_}", G) if dg == 2 else topology("ring", G)
                    val = lambda A: sgn * sum(sc[i][j] for i in range(G) for j in range(G) if A[i][j])
                    imp = True
                    while imp:
                        imp = False; E_ = [(i, j) for i in range(G) for j in range(G) if A_[i][j]]
                        for (i, j) in E_:
                            for (k, l) in E_:
                                if len({i, k}) < 2 or len({j, l}) < 2 or i == l or k == j or A_[i][l] or A_[k][j] or not A_[i][j] or not A_[k][l]: continue
                                if sgn * (sc[i][l] + sc[k][j] - sc[i][j] - sc[k][l]) > 1e-12:
                                    A_[i][j] = A_[k][l] = 0; A_[i][l] = A_[k][j] = 1; imp = True
                    if bv is None or val(A_) > bv: best, bv = [r[:] for r in A_], val(A_)
                return best
            tot = [[sum(sl[i][j] for sl in score) for j in range(G)] for i in range(G)]
            dg = m_ // G
            if kind == "R": AL = [row_adj(tot, dg)] * nL
            elif kind in "BA" and kind: AL = [bal_adj(tot, dg, 1 if kind == "B" else -1)] * nL
            else: AL = [top_adj(score[l]) for l in range(nL)] if per_layer else [top_adj(tot)] * nL  # per-layer or shared graph
            res[meth + "_score"] = score; res[meth + "_adj"] = AL
            log(f"learned adjacency (top {m_} edges{' per layer' if per_layer else ''}): {AL if per_layer else AL[0]}")
            big = merge_width(S); torch.manual_seed(a.seed + 7); masks = {}
            for li, b in enumerate(big.blocks):
                for n in ("qkv", "o", "fc", "pr"):
                    w = getattr(b, n).weight; masks[w] = topo_mask(w, G, AL[li], 3 if n == "qkv" else 1)
            big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
            def hook2():
                for w, M in masks.items():
                    if w.grad is not None: w.grad.masked_fill_(~M, 0)
            res[meth + "_connector_params"] = int(sum(M.sum().item() for M in masks.values()))
            res[meth] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev, grad_hook=hook2,
                              params=[q for q in big.parameters() if q.requires_grad], log=log)
        elif meth.startswith("topo_"):  # connection-topology study: experts frozen, only allowed connectors train
            # topo_<name>[@L<lo>-<hi>]: <name> in none/all/ring/star/chain/hypercube/rand; layers lo..hi-1 only
            tn, _, lay = meth[5:].partition("@"); R = int(lay[4:]) if lay.startswith("loop") else 1
            SC = int(lay[2:]) if lay.startswith("sc") else 1  # topo_<name>@sc<R>: consensus self-conditioning, R rounds
            lo, hi = (map(int, lay[1:].split("-")) if lay.startswith("L") else (0, a.L))
            if tn.startswith(("kgsim", "kgcomp")):  # KNOWLEDGE-GRAPH wiring from the experts' cross-domain losses:
                # C[i][j] = loss of expert j on expert i's own shard; kgsim<d>: i reads the d experts that know i's domain
                # best (most related); kgcomp<d>: the d that know it worst (most complementary).
                dd = int(tn.lstrip("kgsimcop")); C = [[0.0] * a.K for _ in range(a.K)]
                for i in range(a.K):
                    Di = Data(d=a.data_dir, seq=a.seq, shard=i, n_shards=a.K, shard_mode=a.shard, seed=500 + i)
                    bi = [Di.batch(32) for _ in range(4)]
                    for j in range(a.K):
                        if i != j: C[i][j] = evaluate(S[j], bi)
                A = [[0] * a.K for _ in range(a.K)]
                for i in range(a.K):
                    js = sorted((j for j in range(a.K) if j != i), key=lambda j: C[i][j], reverse=tn.startswith("kgcomp"))[:dd]
                    for j in js: A[i][j] = 1
                res[meth + "_cross_loss"] = C; res[meth + "_adj"] = A
            else: A = topology(tn, a.K, seed=a.seed)
            big = merge_width(S); torch.manual_seed(a.seed + 7)
            if R > 1: big.set_loops(R)  # topo_<name>@loopR: same wiring, block stack reused R times (multi-hop per pass)
            if SC > 1: big.set_selfcond(SC)
            masks = {}
            for l, b in enumerate(big.blocks):
                for n in ("qkv", "o", "fc", "pr"):
                    w = getattr(b, n).weight
                    masks[w] = topo_mask(w, a.K, A, 3 if n == "qkv" else 1) if lo <= l < hi else torch.zeros_like(w, dtype=torch.bool)
            big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
            def hook():
                for w, M in masks.items():
                    if w.grad is not None: w.grad.masked_fill_(~M, 0)
            res[meth + "_connector_params"] = int(sum(M.sum().item() for M in masks.values()))
            res[meth + "_edges"] = int(sum(map(sum, A)))
            hd_ = expert_dropout(big, a.K, a.d) if lay == "xdrop" else None  # topo_<name>@xdrop: denoising composition
            res[meth] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev,
                              grad_hook=hook, params=[q for q in big.parameters() if q.requires_grad], log=log)
            if hd_ is not None: hd_.remove()
            if a.miss: res[meth + "_miss1"] = miss_one(big, a.K, a.d, vb)
            if a.swap:
                bs_ = copy.deepcopy(big); insert_expert(bs_, replacement_expert(), 0, a.K); res[meth + "_swap0"] = evaluate(bs_, vb)
                swap_tests(meth, big, hook, [q for q in big.parameters() if q.requires_grad])
        elif meth.startswith(("bus@", "abus@", "mbus@", "sbus@", "pbus@", "pbusf@", "gbus@")):  # (attention-/mean-)BUS connectors (e2d/bus.py), cost linear in K
            from e2d.bus import add_bus, add_attn_bus
            if meth.startswith("abus@"): add_bus = add_attn_bus
            if meth.startswith("mbus@"): add_bus = lambda big_, K_, r__, f_=add_bus, **kw: f_(big_, K_, r__, mean=True, **kw)
            if meth.startswith("sbus@"): add_bus = lambda big_, K_, r__, f_=add_bus, **kw: f_(big_, K_, r__, mean="sqrt", **kw)
            if meth.startswith(("pbus@", "pbusf@")): add_bus = lambda big_, K_, r__, f_=add_bus, **kw: f_(big_, K_, r__, mean="mup", **kw)
            if meth.startswith("gbus@"): add_bus = lambda big_, K_, r__, f_=add_bus, **kw: f_(big_, K_, r__, mean="mup", gated=True, **kw)
            ftune = meth.startswith("pbusf@")  # pbusf: experts ALSO adapt, at lr/10 (block-diagonal only; emb/pos frozen)
            parts_ = meth.split("@"); ext = parts_[2] if len(parts_) > 2 else ""  # bus@r[+topo][@loopR | @scR]
            rr, _, tp = parts_[1].partition("+")  # bus@r+<topology>: HYBRID = full-rank local links + rank-r global bus
            rr, _, wh = rr.partition("~")  # bus@r~qkv.fc: put the bus only on these linears (placement ablation)
            if wh: add_bus = (lambda f_, w_: (lambda big_, K_, r__: f_(big_, K_, r__, where=tuple(w_.split(".")))))(add_bus, wh)
            r_ = int(rr); big = merge_width(S); torch.manual_seed(a.seed + 7); At = topology(tp, a.K, seed=a.seed) if tp else None
            masks = {getattr(b_, n).weight: (topo_mask(getattr(b_, n).weight, a.K, At, 3 if n == "qkv" else 1) if At else
                     torch.zeros_like(getattr(b_, n).weight, dtype=torch.bool))
                     for b_ in big.blocks for n in ("qkv", "o", "fc", "pr")}  # experts frozen; only topology blocks (if any) train
            big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
            bus_ps = add_bus(big, a.K, r_)
            if ext.startswith("loop"): big.set_loops(int(ext[4:]))  # HRM-style: global bus + recurrence
            if ext.startswith("sc"): big.set_selfcond(int(ext[2:]))
            res[meth + "_init"] = evaluate(big, vb)
            def hook():
                for w, M in masks.items():
                    if w.grad is not None: w.grad.masked_fill_(~M, 0)
            res[meth + "_connector_params"] = int(sum(q.numel() for q in bus_ps) + sum(M.sum().item() for M in masks.values()))
            hd_ = expert_dropout(big, a.K, a.d) if ext == "xdrop" else None
            pg = [q for q in big.parameters() if q.requires_grad]
            if ftune:  # experts' (block-diagonal) weights train at lr/10; bus, norms and head at the full lr
                for M in masks.values(): M.copy_(~offdiag_mask(M, a.K, 3 if M.shape[0] == 3 * M.shape[1] else 1).bool())
                ids = {id(w) for w in masks}; pg = [{"params": [q for q in pg if id(q) not in ids]},
                                                     {"params": [q for q in pg if id(q) in ids], "lr_mult": 0.1}]
            res[meth] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev,
                              grad_hook=hook, params=pg, log=log)
            if hd_ is not None: hd_.remove()
            if a.miss: res[meth + "_miss1"] = miss_one(big, a.K, a.d, vb)
            if a.swap:
                bs_ = copy.deepcopy(big); insert_expert(bs_, replacement_expert(), 0, a.K); res[meth + "_swap0"] = evaluate(bs_, vb)
                swap_tests(meth, big, hook, [q for q in big.parameters() if q.requires_grad])
        elif meth.startswith("c2f"):  # cross-then-full: heal connectors first (H*f), then unfreeze everything
            f = float(meth.split("@f")[1]) if "@f" in meth else 0.5
            big = merge_width(S); res[meth + "_init"] = evaluate(big, vb); torch.manual_seed(a.seed + 7)
            h1 = int(a.H * f); hk, ps_ = cross_only(big, a.K)
            c1 = train(big, D, h1, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=max(1, h1 // 3), log=log, grad_hook=hk, params=ps_)
            for q in big.parameters(): q.requires_grad_(True)
            c2 = train(big, D, a.H - h1, bs=a.bs, lr=a.hlr * 0.5, warm=20, vb=vb, eval_every=max(1, (a.H - h1) // 3), log=log)
            res[meth] = c1 + [(h1 + s_, v) for s_, v in c2]
        elif meth.startswith("hier") and not meth.startswith("hier3"):  # hierarchical E2D: merge pairs, heal (parallelisable), merge again, heal
            assert a.K % 2 == 0  # K/2 pairs healed in parallel, then ONE exact merge of all pairs
            hb, _, hopt = meth.partition("@")  # hier@H1-H2: the healing budget split between the two levels
            H1_, H2_ = (map(int, hopt.split("-")) if hopt else (a.H1, a.H2))
            pairs = []; order = list(range(a.K))  # WHO IS PAIRED WITH WHOM: hier = neighbouring (related) domain shards,
            if hb.startswith("hierf"): order = [j for i_ in range(a.K // 2) for j in (i_, i_ + a.K // 2)]  # hierf: FAR pairs
            if hb.startswith("hierp"): random.Random(int(hb[5:] or 0)).shuffle(order)  # hierp<s>: random pairs
            Sh = [S[j] for j in order]; res[meth + "_order"] = order
            for i in range(0, a.K, 2):
                pm = merge_width(Sh[i:i + 2]); torch.manual_seed(a.seed + i)
                hk, ps_ = cross_only(pm, 2) if hb == "hierc" else (None, None)  # hierx: full heal at level 1, cross-only at level 2
                Dp = D
                if hb.startswith("hierd"):  # hierd<p>: a fraction p (percent; default 100) of the batches from the pair's own shards  # DOMAIN-healed pairs: each pair heals only on its members' shards (keeps the
                    # pairs specialised, i.e. the ensemble gain Delta of the exact top merge large; Proposition 3)
                    class _Mix:
                        def __init__(s_, ds, p): s_.ds, s_.t, s_.p, s_.g = ds, 0, p, random.Random(900 + i)
                        def batch(s_, bs, split="train"):
                            if s_.g.random() >= s_.p: return D.batch(bs, split)
                            s_.t += 1; return s_.ds[s_.t % len(s_.ds)].batch(bs, split)
                    Dp = _Mix([Data(d=a.data_dir, seq=a.seq, shard=j, n_shards=a.K, shard_mode=a.shard, seed=700 + j) for j in (i, i + 1)],
                              int(hb[5:] or 100) / 100)
                h_ = train(pm, Dp, H1_, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=H1_, log=log, grad_hook=hk, params=ps_)
                res[f"{meth}_pair{i//2}"] = h_; pairs.append(pm)
            big = merge_width(pairs); res[meth + "_init"] = evaluate(big, vb)
            hk, ps_ = cross_only(big, a.K // 2) if hb in ("hierc", "hierx") else (None, None)
            res[meth + "_budget"] = {"H1_per_pair": H1_, "H2": H2_, "flat_equiv_steps": H1_ * 2 / a.K + H2_}  # K/2 pairs x (2/K)^2
            res[meth] = (train(big, D, H2_, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=max(1, H2_ // 5), log=log, grad_hook=hk, params=ps_)
                         if H2_ > 0 else res[meth + "_init"])  # H2=0: just merge the healed pairs exactly
        elif meth.startswith("lottery@"):  # LOTTERY CONNECTORS: heal all cross blocks for H/3 steps, keep the top-p% cross
            # weights by |change| (per matrix), REWIND them to 0 (= exact ensemble again), re-heal H steps with that sparse mask
            pct = float(meth.split("@")[1]); big = merge_width(S); torch.manual_seed(a.seed + 7)
            w0 = {id(getattr(b_, n).weight): getattr(b_, n).weight.detach().clone() for b_ in big.blocks for n in ("qkv", "o", "fc", "pr")}
            hk, ps_ = cross_only(big, a.K); h1 = max(1, a.H // 3)
            res[meth + "_probe"] = train(big, D, h1, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=h1, log=log, grad_hook=hk, params=ps_)
            big2 = merge_width(S); masks = {}
            for b1, b2 in zip(big.blocks, big2.blocks):
                for n in ("qkv", "o", "fc", "pr"):
                    w1, w2 = getattr(b1, n).weight, getattr(b2, n).weight; off = offdiag_mask(w2, a.K, 3 if n == "qkv" else 1).bool()
                    dlt = (w1.detach() - w0[id(w1)]).abs()[off]; kk = max(1, int(dlt.numel() * pct / 100))
                    th = dlt.kthvalue(dlt.numel() - kk + 1).values
                    masks[w2] = off & ((w1.detach() - w0[id(w1)]).abs() >= th)
            big = big2; big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
            def hook():
                for w, M in masks.items():
                    if w.grad is not None: w.grad.masked_fill_(~M, 0)
            res[meth + "_connector_params"] = int(sum(M.sum().item() for M in masks.values()))
            # per-pair block density of the kept weights (layer 0, fc): which expert pairs did the lottery pick?
            M0 = masks[big.blocks[0].fc.weight]; do_, di_ = M0.shape[0] // a.K, M0.shape[1] // a.K
            res[meth + "_pair_density_fc0"] = [[round(M0[i * do_:(i + 1) * do_, j * di_:(j + 1) * di_].float().mean().item(), 3)
                                                for j in range(a.K)] for i in range(a.K)]
            res[meth] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev, grad_hook=hook,
                              params=[q for q in big.parameters() if q.requires_grad], log=log)
        elif meth.startswith("hier3@"):  # THREE-level: pairs heal H1, merge to quads, quads heal H2, ONE exact merge of the quads
            H1_, H2_ = map(int, meth[6:].split("-")); assert a.K % 4 == 0
            pairs = []
            for i in range(0, a.K, 2):
                pm = merge_width(S[i:i + 2]); torch.manual_seed(a.seed + i)
                res[f"{meth}_pair{i // 2}"] = train(pm, D, H1_, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=H1_, log=log); pairs.append(pm)
            quads = []
            for i in range(0, len(pairs), 2):
                qm = merge_width(pairs[i:i + 2]); res[f"{meth}_quad{i // 2}_init"] = evaluate(qm, vb); torch.manual_seed(a.seed + 50 + i)
                if H2_ > 0: res[f"{meth}_quad{i // 2}"] = train(qm, D, H2_, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=H2_, log=log)
                quads.append(qm)
            big = merge_width(quads); res[meth + "_init"] = evaluate(big, vb); res[meth] = res[meth + "_init"]
            res[meth + "_budget"] = {"flat_equiv_steps": H1_ * 2 / a.K + H2_ * 4 / a.K, "sequential": H1_ * 4 / a.K ** 2 + H2_ * 16 / a.K ** 2}
        elif meth.startswith("hbus@"):  # HIERARCHICAL BUS: dense groups of g experts healed in parallel (cheap: width g*d),
            # merged EXACTLY, then a muP bus across the K/g groups (cost linear in the number of groups). hbus@g-H1-H2-r
            from e2d.bus import add_bus
            g_, H1_, H2_, r_ = map(int, meth[5:].split("-")); G_ = a.K // g_; groups = []
            for i in range(0, a.K, g_):
                pm = merge_width(S[i:i + g_]); torch.manual_seed(a.seed + i)
                if H1_ > 0: res[f"{meth}_grp{i // g_}"] = train(pm, D, H1_, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=H1_, log=log)
                groups.append(pm)
            big = merge_width(groups); res[meth + "_init"] = evaluate(big, vb)
            for q in big.parameters(): q.requires_grad_(False)
            bus_ps = add_bus(big, G_, r_, mean="mup") if H2_ > 0 and r_ > 0 else []
            res[meth + "_connector_params"] = int(sum(q.numel() for q in bus_ps))
            # cost in units of one block-diagonal K-expert step: a dense group step costs g^2/g = g per expert-slot
            res[meth + "_budget"] = {"level1_flat_units": g_ * H1_, "level1_sequential_frac": g_ * g_ / a.K, "H2": H2_}
            res[meth] = (train(big, D, H2_, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=max(1, H2_ // 5), log=log, params=bus_ps)
                         if bus_ps else res[meth + "_init"])
        elif meth == "grow1":  # Net2Net-style: ONE small trained K*T steps on all data, duplicated K times
            sp = f"{OUT}/single.pt"; m1 = GPT(d=a.d, L=a.L, h=a.h, T=a.seq)
            if os.path.exists(sp): m1.load_state_dict(torch.load(sp))
            else:
                torch.manual_seed(a.seed + 99); m1 = GPT(d=a.d, L=a.L, h=a.h, T=a.seq)
                train(m1, Data(d=a.data_dir, seq=a.seq, seed=99), a.K * a.T, bs=a.bs, lr=a.lr); torch.save(m1.state_dict(), sp)
            res["single_long"] = evaluate(m1, vb)
            big = merge_width([m1] * a.K)
            with torch.no_grad():  # break symmetry: tiny noise on cross blocks
                for b in big.blocks:
                    for n in ("qkv", "o", "fc", "pr"):
                        w = getattr(b, n).weight; w.add_(1e-3 * torch.randn_like(w) * offdiag_mask(w, a.K, 3 if n == "qkv" else 1))
            res[meth + "_init"] = evaluate(big, vb)
            res[meth] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev, log=log)
        elif meth.startswith("gws@"):  # GLOBAL WORKSPACE: persistent rank-r stream shared across experts AND layers (e2d/bus.py)
            from e2d.bus import add_workspace
            r_ = int(meth.split("@")[1]); big = merge_width(S); torch.manual_seed(a.seed + 7)
            masks = {getattr(b_, n).weight: torch.zeros_like(getattr(b_, n).weight, dtype=torch.bool)
                     for b_ in big.blocks for n in ("qkv", "o", "fc", "pr")}  # experts frozen
            big.emb.weight.requires_grad_(False); big.pos.requires_grad_(False)
            ws_ps = add_workspace(big, a.K, a.d, r_); res[meth + "_init"] = evaluate(big, vb)
            def hook():
                for w, M in masks.items():
                    if w.grad is not None: w.grad.masked_fill_(~M, 0)
            res[meth + "_connector_params"] = int(sum(q.numel() for q in ws_ps))
            res[meth] = train(big, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev,
                              grad_hook=hook, params=[q for q in big.parameters() if q.requires_grad], log=log)
            if a.miss: res[meth + "_miss1"] = miss_one(big, a.K, a.d, vb)
        elif meth.startswith("mot"):  # MoT-style baseline (Mixture of Training, sabry2026mot) at E2D's phase-A FLOPs
            # 1) scaffold: a dense model of the TARGET size trained on all data; 2) worker k trains only layers l % K == k
            # inside the frozen scaffold on its own shard; 3) the trained layers are reassembled; 4) the same H heal steps.
            assert a.K <= a.L, "MoT needs at least one layer per worker"
            f_ = float(meth.split("@f")[1]) if "@f" in meth else 0.5
            budget = a.K * a.T * c_s / c_b                     # big-model step-equivalents of E2D's phase A
            Ts = int(budget * f_)
            frac = sum(1 for l in range(a.L) if l % a.K == 0) / a.L
            w_cost = (1 + 2 * frac) / 3                         # worker step: full forward + backward of its layers only (favours MoT)
            Tw = max(1, int((budget - Ts) / a.K / w_cost))
            scaf = GPT(d=a.d * a.K, L=a.L, h=a.h * a.K, T=a.seq); torch.manual_seed(a.seed + 11)
            train(scaf, D, Ts, bs=a.bs, lr=a.lr, log=log); res[meth + "_scaffold"] = evaluate(scaf, vb)
            asm = copy.deepcopy(scaf)
            for k in range(a.K):
                w = copy.deepcopy(scaf); [q.requires_grad_(False) for q in w.parameters()]
                lay = [l for l in range(a.L) if l % a.K == k]; ps = [q for l in lay for q in w.blocks[l].parameters()]
                for q in ps: q.requires_grad_(True)
                Dk = Data(d=a.data_dir, seq=a.seq, shard=k, n_shards=a.K, shard_mode=a.shard, seed=k)
                train(w, Dk, Tw, bs=a.bs, lr=a.lr, params=ps)
                for l in lay: asm.blocks[l].load_state_dict(w.blocks[l].state_dict())
            res[meth + "_steps"] = {"scaffold": Ts, "per_worker": Tw, "heal": a.H}
            res[meth + "_assembled"] = evaluate(asm, vb); big = asm
            res[meth] = train(asm, D, a.H, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=ev, log=log)
        elif meth.startswith("btx") or meth.startswith("hbtx@") or meth.startswith("moe_flop") or meth.startswith("moebranch@"):  # BTX baseline (Sukhbaatar et al. 2024): AVERAGE the experts' non-FFN weights (embeddings,
            # attention, norms, head), keep their FFNs as a top-2 mixture of experts with a learned router, fine-tune all
            # for H steps. Meaningful with a shared seed (--seed_steps); without one it is the 'naive' average.
            class MoEBlock(torch.nn.Module):
                def __init__(s_, base, fcs, prs, K_, top=2):
                    super().__init__(); s_.b, s_.fcs, s_.prs, s_.top = base, torch.nn.ModuleList(fcs), torch.nn.ModuleList(prs), top
                    s_.router = torch.nn.Linear(base.o.weight.shape[0], K_, bias=False); torch.nn.init.normal_(s_.router.weight, std=0.02)
                def forward(s_, x):
                    b = s_.b; B_, T_, D_ = x.shape
                    q, k_, v = b.qkv(b.n1(x)).split(D_, -1); nh = D_ // b.hd
                    q, k_, v = (t.view(B_, T_, nh, b.hd).transpose(1, 2) for t in (q, k_, v))
                    x = x + b.o(F.scaled_dot_product_attention(q, k_, v, is_causal=True).transpose(1, 2).reshape(B_, T_, D_))
                    h_ = b.n2(x); val, idx = s_.router(h_).topk(s_.top, -1); w_ = val.softmax(-1)
                    out = 0
                    for e, (fc_, pr_) in enumerate(zip(s_.fcs, s_.prs)):
                        g_ = (w_ * (idx == e)).sum(-1, keepdim=True); out = out + g_ * pr_(F.gelu(fc_(h_)))
                    return x + out
            def build_btx(Sg):
                torch.manual_seed(a.seed + 7); m = GPT(d=a.d, L=a.L, h=a.h, T=a.seq)
                avg = {kk: sum(q.state_dict()[kk] for q in Sg) / len(Sg) for kk in m.state_dict()}; m.load_state_dict(avg)
                for l in range(a.L):
                    m.blocks[l] = MoEBlock(m.blocks[l], [copy.deepcopy(q.blocks[l].fc) for q in Sg], [copy.deepcopy(q.blocks[l].pr) for q in Sg], len(Sg))
                    m.blocks[l].b.fc = m.blocks[l].b.pr = None
                return m
            if meth.startswith("moe_flop"):  # CONTROL for BTX: the SAME top-2 MoE architecture trained FROM SCRATCH on all
                # data for the whole FLOP budget (phase A + healing, as small_flop). moe_flop@<f>: f x that budget.
                # Does BTX gain from the experts, or only from being a (capacity-rich) MoE?
                f_ = float(meth.split("@")[1]) if "@" in meth else 1.0
                bm_ = int(meth.split("@b")[1]) if "@b" in meth else 1  # moe_flop@1@b8: 8x batch, 8x fewer steps (same FLOPs)
                steps = int(f_ * (a.K * a.T + a.H * c_b / c_s)) // bm_; torch.manual_seed(a.seed + 98)
                m0 = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); Sg = []
                for k_ in range(a.K):  # shared non-FFN init (averaging returns m0), private random FFNs
                    q = copy.deepcopy(m0); torch.manual_seed(a.seed + 1000 + k_)
                    for b_ in q.blocks: b_.fc.apply(GPT._init); torch.nn.init.normal_(b_.pr.weight, std=0.02 / math.sqrt(2 * a.L))
                    Sg.append(q)
                big = build_btx(Sg); res[meth + "_params"] = sum(q.numel() for q in big.parameters()); res[meth + "_steps"] = steps
                res[meth] = train(big, Data(d=a.data_dir, seq=a.seq, seed=99), steps, bs=a.bs * bm_, lr=a.lr, vb=vb, eval_every=max(1, steps // 10), log=log)
            elif meth.startswith("moebranch@"):  # LATE BRANCHING: the MoE is trained JOINTLY for a fraction f of the moe_flop budget,
                # then K copies continue INDEPENDENTLY on their domain shards ((1-f) N / K steps each, i.e. equal FLOPs, no
                # communication) and are weight-averaged. moebranch@f@seq: control, phase 2 is ONE joint continuation of (1-f) N
                # steps with the same restarted schedule. The batch-size reading predicts a cost that shrinks as f grows.
                fr_ = float(meth.split("@")[1]); seq_ = meth.endswith("@seq"); N_ = int(a.K * a.T + a.H * c_b / c_s)
                torch.manual_seed(a.seed + 98); m0 = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); Sg = []
                for k_ in range(a.K):
                    q = copy.deepcopy(m0); torch.manual_seed(a.seed + 1000 + k_)
                    for b_ in q.blocks: b_.fc.apply(GPT._init); torch.nn.init.normal_(b_.pr.weight, std=0.02 / math.sqrt(2 * a.L))
                    Sg.append(q)
                big = build_btx(Sg); n1 = int(fr_ * N_); n2 = N_ - n1
                res[meth + "_joint"] = train(big, Data(d=a.data_dir, seq=a.seq, seed=99), n1, bs=a.bs, lr=a.lr, vb=vb, eval_every=n1, log=log) if n1 else None
                if seq_: res[meth] = train(big, Data(d=a.data_dir, seq=a.seq, seed=98), n2, bs=a.bs, lr=a.lr, vb=vb, eval_every=max(1, n2 // 4), log=log)
                else:
                    br = []
                    for k_ in range(a.K):
                        q = copy.deepcopy(big); Dk = Data(d=a.data_dir, seq=a.seq, shard=k_, n_shards=a.K, shard_mode=a.shard, seed=500 + k_)
                        res[f"{meth}_br{k_}"] = train(q, Dk, n2 // a.K, bs=a.bs, lr=a.lr, vb=vb, eval_every=n2 // a.K, log=log); br.append(q.state_dict())
                    big.load_state_dict({kk: sum(sd[kk].float() for sd in br) / a.K for kk in br[0]})
                    res[meth] = evaluate(big, vb)
            elif meth.startswith("hbtx@"):  # HYBRID hbtx@<g>@x<m>: BTX inside groups of g experts (each fine-tuned H*m steps,
                # in parallel), then the groups are composed by an EXACT merge (= logit average, no top-level healing)
                g_ = int(meth.split("@")[1]); Hb = int(a.H * float(meth.split("@x")[1])); Ms = []
                for gi in range(a.K // g_):
                    mg = build_btx(S[gi * g_:(gi + 1) * g_]); res[f"{meth}_grp{gi}"] = train(mg, D, Hb, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=Hb, log=log)
                    mg.eval(); Ms.append(mg)
                res[meth + "_steps_per_group"] = Hb
                res[meth] = evaluate(lambda x: sum(q(x) for q in Ms) / len(Ms), vb); big = Ms[0]
            else:
                big = build_btx(S); res[meth + "_init"] = evaluate(big, vb)
                res[meth + "_params"] = sum(q.numel() for q in big.parameters())
                Hb = int(a.H * float(meth.split("@x")[1])) if "@x" in meth else a.H  # btx@x8: 8x longer fine-tune (~E2D heal FLOPs)
                res[meth + "_steps"] = Hb
                res[meth] = train(big, D, Hb, bs=a.bs, lr=a.hlr, warm=20, vb=vb, eval_every=max(1, Hb // 5), log=log)
        elif meth.startswith("diloco@"):  # DiLoCo baseline (Douillard et al. 2023): K workers each train a COPY of the dense
            # merged-size model on their own shard; every Hin inner AdamW steps the outer Nesterov SGD (lr 0.7, momentum 0.9)
            # applies the averaged parameter delta. Same total FLOPs as dense_flop (= E2D), split over K workers.
            # diloco@<Hin>[@iid]: iid -> every worker samples the full data (otherwise the same domain shards as E2D)
            parts_ = meth.split("@"); Hin = int(parts_[1]); iid = len(parts_) > 2 and parts_[2] == "iid"
            total = int(a.H + a.K * a.T * c_s / c_b); per = max(1, total // a.K); R = max(1, round(per / Hin))
            torch.manual_seed(a.seed + 11); big = GPT(d=a.d * a.K, L=a.L, h=a.h * a.K, T=a.seq)
            outer = torch.optim.SGD(big.parameters(), lr=0.7, momentum=0.9, nesterov=True)
            W_ = [copy.deepcopy(big) for _ in range(a.K)]
            O_ = [torch.optim.AdamW(w.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0) for w in W_]
            Dk = [D if iid else Data(d=a.data_dir, seq=a.seq, shard=k, n_shards=a.K, shard_mode=a.shard, seed=300 + k) for k in range(a.K)]
            hist, step = [], 0
            for rnd in range(R):
                for k in range(a.K):
                    W_[k].load_state_dict(big.state_dict()); W_[k].train()
                    for i_ in range(Hin):
                        st = rnd * Hin + i_; f_ = min(1, (st + 1) / 50); cos_ = 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * st / (R * Hin)))
                        for gp in O_[k].param_groups: gp["lr"] = a.lr * f_ * cos_
                        x, y = Dk[k].batch(a.bs); loss = W_[k](x, y)
                        O_[k].zero_grad(set_to_none=True); loss.backward()
                        torch.nn.utils.clip_grad_norm_(W_[k].parameters(), 1.0); O_[k].step()
                with torch.no_grad():  # outer gradient = theta - mean_k theta_k
                    for p_, *ws in zip(big.parameters(), *[w.parameters() for w in W_]): p_.grad = p_ - sum(ws) / a.K
                outer.step(); outer.zero_grad(set_to_none=True)
                if (rnd + 1) % max(1, R // 5) == 0 or rnd == R - 1:
                    big.eval(); hist.append(((rnd + 1) * Hin * a.K, evaluate(big, vb))); log(f"  diloco round {rnd+1}/{R} val {hist[-1][1]:.4f}")
            res[meth + "_budget"] = {"total_worker_steps": R * Hin * a.K, "rounds_of_communication": R, "inner_steps": Hin}
            res[meth] = hist
        elif meth.startswith("small_flop"):  # ONE small expert-sized model trained for ALL the FLOPs (phase A + healing):
            # the token-efficiency baseline. small_flop@<f>: f x that budget (default 1).
            f_ = float(meth.split("@")[1]) if "@" in meth else 1.0
            steps = int(f_ * (a.K * a.T + a.H * c_b / c_s)); torch.manual_seed(a.seed + 99)
            m = GPT(d=a.d, L=a.L, h=a.h, T=a.seq); res[meth + "_steps"] = steps
            res[meth] = train(m, Data(d=a.data_dir, seq=a.seq, seed=99), steps, bs=a.bs, lr=a.lr, vb=vb, eval_every=max(1, steps // 10), log=log)
            big = m
        elif meth.startswith("dense"):
            base, _, opt_ = meth.partition("@")  # e.g. dense_flop@lr1e-3, dense_long@x4
            G = a.K if base == "dense_G" else 1
            d = a.d if G > 1 else a.d * a.K
            h = a.h if G > 1 else a.h * a.K
            steps = a.H
            lr_ = float(opt_[2:]) if opt_.startswith("lr") else a.lr
            if base == "dense_long": steps = int(a.H * float(opt_[1:]))
            if base == "dense_flop":  # same total FLOPs as K*T small steps + H heal steps
                steps = int(a.H + a.K * a.T * c_s / c_b)
            m = GPT(G=G, d=d, L=a.L, h=h, T=a.seq)
            res[meth] = train(m, D, steps, bs=a.bs, lr=lr_, vb=vb, eval_every=max(1, steps // 5), log=log)
        if a.save and meth != "ens":  # keep final models for benchmark evaluation
            fm = m if meth.startswith("dense") else big
            torch.save({"cfg": fm.cfg, "state": fm.state_dict()}, f"{OUT}/{meth}.pt")
        log(f"{meth}: {res[meth] if not isinstance(res[meth], list) else res[meth][-1]} ({time.time()-t:.0f}s)")
        save()
    save()
