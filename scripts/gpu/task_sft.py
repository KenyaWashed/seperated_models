"""Task-specialised experts from ONE base (short full fine-tunes stay close to the base, so BTX averaging works), and
the BTX router fine-tune that composes them.
  expert:  python scripts/gpu/task_sft.py --base Qwen/Qwen2.5-0.5B --group reading --steps 2000 --out /kaggle/working/x_reading
  MTL:     ... --group all --steps 6000 --out /kaggle/working/x_all            (equal-compute single-model baseline)
  BTX:     ... --btx dirA,dirB,dirC --group all --steps 500 --out /kaggle/working/btx   (trains the routers only)
Loss: 0-shot multiple choice in the evaluation templates; cross-entropy over the options' summed log-likelihoods (the
quantity evaluate.py ranks), plus the LM loss of the gold continuation."""
import argparse, json, math, os, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.task_data import GROUPS, group_names, mixture, as_pairs

p = argparse.ArgumentParser()
p.add_argument("--base", default="Qwen/Qwen2.5-0.5B"); p.add_argument("--group", default="reading")
p.add_argument("--steps", type=int, default=2000); p.add_argument("--bs", type=int, default=8); p.add_argument("--lr", type=float, default=1e-5)
p.add_argument("--out", required=True); p.add_argument("--hours", type=float, default=11.0); p.add_argument("--device", default="cuda")
p.add_argument("--btx", default=""); p.add_argument("--top_k", type=int, default=2); p.add_argument("--ctx", type=int, default=384)
p.add_argument("--cap", type=int, default=None, help="max examples per task (smoke tests)"); p.add_argument("--lm_w", type=float, default=0.1)
p.add_argument("--optim", default="adamw", choices=["adamw", "adafactor"], help="adafactor: factored second moments, no first moment (fits a 1.17B full fine-tune on a T4)")
p.add_argument("--seed", type=int, default=0, help="data order + init seed (different seeds -> soup of same-task experts)")
p.add_argument("--lora", type=int, default=0, help="LoRA rank on all linear layers (memory-light; merged into full weights at save)")
p.add_argument("--lori", action="store_true", help="with --lora: LoRI-D (arXiv 2504.07448), keep A frozen at its random init, train only B")
p.add_argument("--osrm", type=int, default=0, help="with --lora: OSRM-style init (arXiv 2505.22934): each LoRA A starts in the r least-used input directions of the OTHER branches' tasks (smallest eigenvectors of their input covariance over N items per task)")
p.add_argument("--save_adapter", action="store_true", help="with --lora: save only the LoRA adapter (small; E2D-1.2B merges adapters)")
p.add_argument("--holdout", type=int, default=0, help="hold out the last N TRAIN examples per task; evaluate MC accuracy on them every --eval_every steps and save the BEST step (fights the overfit seen in x_reading2)")
p.add_argument("--balance_groups", action="store_true", help="with --group all: round-robin over the reading/knowledge/common groups (each group sees the data its E2D branch saw; the multi-task control)")
p.add_argument("--alloc_self", type=float, default=0.0, help="exposure allocation (arXiv 2612.30467): sample the branch's own group with this probability and the other in-distribution groups uniformly with the rest")
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--fisher", type=int, default=0, help="no training: diagonal empirical Fisher of the MC loss over N examples -> OUT/fisher.pt (mean-normalised, fp16)")
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
if a.btx:
    from e2d.hf_btx import build_btx
    members = a.btx.split(","); tok = AutoTokenizer.from_pretrained(members[0])
    m = build_btx(members, top_k=a.top_k, dtype=torch.float32)
    for n_, q in m.named_parameters(): q.requires_grad_(".router." in n_)
    lr = a.lr if a.lr != 1e-5 else 1e-3
else:
    tok = AutoTokenizer.from_pretrained(a.base); m = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32); lr = a.lr
m.config.use_cache = False; m.to(dev).train()
if dev == "cuda": m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
PM = None
if a.lora:  # LoRA modules are injected into m's own submodules, so m(...) below already uses them
    from peft import LoraConfig, get_peft_model
    m.enable_input_require_grads()
    COV = {}
    if a.osrm:  # input covariance of every Linear on the other branches' train inputs (base model, before LoRA)
        others = [g for g in ("reading", "knowledge", "common") if g != a.group]; hs, cnt = [], [0]
        def _hook(name):
            def f(mod, inp, out):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float(); COV[name] = COV.get(name, 0) + x.t() @ x
            return f
        for n_, mod in m.named_modules():
            if isinstance(mod, torch.nn.Linear) and not n_.endswith("lm_head"): hs.append(mod.register_forward_hook(_hook(n_)))
        with torch.no_grad():
            for g in others:
                itg = mixture(group_names(g), seed=a.seed + 7)
                for _ in range(a.osrm):
                    _, ex = next(itg); pairs, _g = as_pairs(ex)
                    ids = tok(pairs[0][0] + pairs[0][1])["input_ids"][-256:]
                    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"): m(input_ids=torch.tensor([ids], device=dev))
        for h in hs: h.remove()
        print("osrm covariances", len(COV), "others", others, flush=True)
    PM = get_peft_model(m, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0, target_modules="all-linear", exclude_modules=["lm_head"]))
    if a.osrm:
        done = 0
        for n_, mod in PM.named_modules():
            if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                key = n_.replace("base_model.model.", "", 1)
                if key not in COV: continue
                with torch.no_grad():
                    C = torch.nan_to_num(COV.pop(key).double().cpu()); C = (C + C.t()) / 2   # CPU float64: cusolver eigh fails on these
                    C += torch.eye(C.shape[0], dtype=C.dtype) * (1e-6 * C.diagonal().mean().clamp_min(1e-12))
                    ev, V = torch.linalg.eigh(C); A = mod.lora_A["default"].weight
                    Vr = V[:, :A.shape[0]].t().to(A.device, A.dtype); A.copy_(Vr * (A.norm() / Vr.norm()))
                done += 1
        print("osrm init of", done, "LoRA A matrices", flush=True); COV.clear()
    lr = a.lr if a.lr != 1e-5 else 1e-4
    if a.lori:
        for n_, q in m.named_parameters():
            if "lora_A" in n_: q.requires_grad_(False)
params = [q for q in m.parameters() if q.requires_grad]
print(f"trainable {sum(q.numel() for q in params) / 1e6:.1f}M of {sum(q.numel() for q in m.parameters()) / 1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95)) if a.optim == "adamw" else torch.optim.Adafactor(params, lr=lr, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
names = group_names(a.group)
torch.manual_seed(a.seed); HELD = {}
if a.alloc_self:
    def _alloc():
        gs = ("reading", "knowledge", "common"); oth = [g for g in gs if g != a.group]
        its_ = {g: mixture(group_names(g), seed=a.seed, per_task_cap=a.cap) for g in gs}; rng_ = __import__("random").Random(a.seed + 99)
        while True: yield next(its_[a.group if rng_.random() < a.alloc_self else rng_.choice(oth)])
    it = _alloc()
elif a.balance_groups:
    def _balanced():
        its_ = [mixture(group_names(g), seed=a.seed, per_task_cap=a.cap) for g in ("reading", "knowledge", "common")]; i_ = 0
        while True: yield next(its_[i_ % 3]); i_ += 1
    it = _balanced()
else:
    it = mixture(names, seed=a.seed, per_task_cap=a.cap, holdout=a.holdout, held=HELD)
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


def option_scores(pairs):
    """pairs of (context, continuation) texts -> tensor of summed continuation log-probs, per-pair gold-token NLL mean."""
    seqs, spans = [], []
    for c, e in pairs:
        ci = tok(c)["input_ids"][-a.ctx:]; ei = tok(e, add_special_tokens=False)["input_ids"][:64]
        seqs.append(ci + ei); spans.append((len(ci), len(ei)))
    L = max(map(len, seqs)); x = torch.full((len(seqs), L), PAD, dtype=torch.long); am = torch.zeros_like(x)
    for j, s in enumerate(seqs): x[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
    x, am = x.to(dev), am.to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
        h = m.model(input_ids=x, attention_mask=am).last_hidden_state
    out, ntok = [], []
    for j, (lc, le) in enumerate(spans):
        pos = torch.arange(lc - 1, lc + le - 1, device=dev); tgt = x[j, lc:lc + le]
        lp = F.log_softmax(m.lm_head(h[j, pos]).float(), -1).gather(-1, tgt[:, None]).squeeze(-1)
        out.append(lp.sum()); ntok.append(le)
    return torch.stack(out), torch.tensor(ntok, device=dev)


@torch.no_grad()
def held_acc():
    """mean over tasks of the held-out MC accuracy (the quantity evaluate.py ranks)."""
    m.eval(); accs = {}
    for task, D in HELD.items():
        ok = 0
        for ex in D:
            pairs, gold = as_pairs(ex); s_, _ = option_scores(pairs); ok += int(s_.argmax().item() == gold)
        accs[task] = ok / len(D)
    m.train(); return sum(accs.values()) / max(1, len(accs)), accs


t0 = time.time(); stats = {"loss": 0.0, "acc": 0.0, "n": 0}; log = []; best = (-1.0, 0, None)
if a.fisher:  # Fisher-weighted merging (Matena & Raffel 2022; Riemannian variant arXiv 2612.09279): diag empirical FIM
    m.eval(); Fd = {n_: torch.zeros_like(q, dtype=torch.float32) for n_, q in m.named_parameters()}; t0 = time.time()
    for i in range(a.fisher):
        task, ex = next(it); pairs, gold = as_pairs(ex); s_, n_tok = option_scores(pairs)
        F.cross_entropy(s_[None], torch.tensor([gold], device=dev)).backward()
        for n_, q in m.named_parameters():
            if q.grad is not None: Fd[n_] += q.grad.float() ** 2; q.grad = None
        if (i + 1) % 16 == 0: print(json.dumps({"fisher_n": i + 1, "sec": int(time.time() - t0)}), flush=True)
    mu = sum(v.sum() for v in Fd.values()) / sum(v.numel() for v in Fd.values())
    os.makedirs(a.out, exist_ok=True)
    torch.save({n_: (v / mu).clamp(max=6e4).half() for n_, v in Fd.items()}, os.path.join(a.out, "fisher.pt")); print("saved fisher", a.out); sys.exit(0)
for step in range(a.steps):
    lr_t = lr * min(1, (step + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    for g_ in opt.param_groups: g_["lr"] = lr_t
    loss_tot = 0.0
    for _ in range(a.bs):
        task, ex = next(it); pairs, gold = as_pairs(ex)
        s, n = option_scores(pairs)
        loss = F.cross_entropy(s[None], torch.tensor([gold], device=dev)) - a.lm_w * s[gold] / n[gold]
        scaler.scale(loss / a.bs).backward(); loss_tot += loss.item() / a.bs
        stats["acc"] += float(s.argmax().item() == gold) / a.bs
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True)
    stats["loss"] += loss_tot; stats["n"] += 1
    if (step + 1) % 50 == 0 or step + 1 == a.steps:
        r = {"step": step + 1, "loss": round(stats["loss"] / stats["n"], 4), "train_acc": round(stats["acc"] / stats["n"], 4), "sec": int(time.time() - t0)}
        print(json.dumps(r), flush=True); log.append(r); stats = {"loss": 0.0, "acc": 0.0, "n": 0}
    if HELD and not a.btx and ((step + 1) % a.eval_every == 0 or step + 1 == a.steps):
        h, hs = held_acc(); log.append({"step": step + 1, "held": round(h, 4), "held_tasks": {k: round(v, 4) for k, v in hs.items()}})
        print(json.dumps(log[-1]), flush=True)
        if h > best[0]: best = (h, step + 1, {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()})
    if time.time() - t0 > a.hours * 3600: print("time limit", flush=True); break
if best[2] is not None:
    print(json.dumps({"best_step": best[1], "best_held": round(best[0], 4)}), flush=True); m.load_state_dict(best[2])
os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
if a.btx:
    router = {n_: q.detach().cpu() for n_, q in m.named_parameters() if ".router." in n_}
    torch.save({"e2d_btx": True, "members": members, "top_k": a.top_k, "router": router, "log": log}, a.out + ".pt"); print("saved", a.out + ".pt")
else:
    if PM is not None and a.save_adapter:
        PM.save_pretrained(a.out); tok.save_pretrained(a.out); json.dump(log, open(os.path.join(a.out, "sft_log.json"), "w")); print("saved adapter", a.out); sys.exit(0)
    if PM is not None: m = PM.merge_and_unload()
    m.config.use_cache = True; m.half().save_pretrained(a.out); tok.save_pretrained(a.out)
    json.dump(log, open(os.path.join(a.out, "sft_log.json"), "w")); print("saved", a.out)
