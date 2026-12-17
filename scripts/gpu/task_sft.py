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
p.add_argument("--save_adapter", action="store_true", help="with --lora: save only the LoRA adapter (small; E2D-1.2B merges adapters)")
p.add_argument("--save_every", type=int, default=0, help="with --lora --save_adapter: also save intermediate adapters every N steps")
p.add_argument("--fp16_base", action="store_true", help="with --lora on CUDA: load frozen base weights in fp16 to fit larger bases (e.g. 2.6B) on T4")
p.add_argument("--orth_a_slot", default="", help="OSRM (arXiv:2505.22934): i/K orthogonal frozen lora_A subspace slot (e.g. 0/6)")
p.add_argument("--btx_adapters", default="", help="comma-separated LoRA adapter dirs for adapter-based BTX router SFT")
p.add_argument("--btx_base", default="", help="base model ID for --btx_adapters (defaults to --base)")
p.add_argument("--btx_lam", type=float, default=0.5, help="non-FFN task-arithmetic lambda for --btx_adapters")
p.add_argument("--holdout", type=int, default=0, help="hold out the last N TRAIN examples per task; evaluate MC accuracy on them every --eval_every steps and save the BEST step (fights the overfit seen in x_reading2)")
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--fisher", type=int, default=0, help="no training: diagonal empirical Fisher of the MC loss over N examples -> OUT/fisher.pt (mean-normalised, fp16)")
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu"
if a.btx_adapters:
    from e2d.hf_btx import build_btx_from_adapters
    adapters = a.btx_adapters.split(",")
    base_id = a.btx_base or a.base
    tok = AutoTokenizer.from_pretrained(base_id)
    expert_dtype = torch.float16 if dev == "cuda" else torch.float32
    m = build_btx_from_adapters(base_id, adapters, top_k=a.top_k, dtype=expert_dtype, non_ffn_lam=a.btx_lam)
    for n_, q in m.named_parameters(): q.requires_grad_(".router." in n_)
    lr = a.lr if a.lr != 1e-5 else 1e-3
elif a.btx:
    from e2d.hf_btx import build_btx
    members = a.btx.split(","); tok = AutoTokenizer.from_pretrained(members[0])
    m = build_btx(members, top_k=a.top_k, dtype=torch.float32)
    for n_, q in m.named_parameters(): q.requires_grad_(".router." in n_)
    lr = a.lr if a.lr != 1e-5 else 1e-3
else:
    tok = AutoTokenizer.from_pretrained(a.base)
    base_dtype = torch.float16 if (a.fp16_base and a.lora and dev == "cuda") else torch.float32
    m = AutoModelForCausalLM.from_pretrained(a.base, dtype=base_dtype); lr = a.lr
m.config.use_cache = False; m.to(dev).train()
if dev == "cuda":
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if a.btx or a.btx_adapters:
        m.enable_input_require_grads()
PM = None
if a.lora:  # LoRA modules are injected into m's own submodules, so m(...) below already uses them
    from peft import LoraConfig, get_peft_model
    m.enable_input_require_grads()
    PM = get_peft_model(m, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, lora_dropout=0.0, target_modules="all-linear", exclude_modules=["lm_head"]))
    if a.orth_a_slot:
        import zlib
        slot_i, slot_k = map(int, a.orth_a_slot.split("/"))
        for pname, pparam in m.named_parameters():
            if ".lora_A." not in pname:
                continue
            r_dim, in_dim = pparam.shape
            mod_seed = zlib.crc32(pname.split(".lora_A.")[0].encode("utf-8")) & 0xFFFFFFFF
            g = torch.Generator(device="cpu").manual_seed(mod_seed)
            rows_need = slot_k * r_dim
            if rows_need <= in_dim:
                q_mat, _ = torch.linalg.qr(torch.randn((in_dim, rows_need), generator=g, dtype=torch.float32), mode="reduced")
                blk = q_mat[:, slot_i * r_dim:(slot_i + 1) * r_dim].T
            else:
                q_mat, _ = torch.linalg.qr(torch.randn((in_dim, in_dim), generator=g, dtype=torch.float32), mode="reduced")
                start = (slot_i * r_dim) % in_dim
                idx = [(start + j) % in_dim for j in range(r_dim)]
                blk = q_mat[:, idx].T
            with torch.no_grad():
                pparam.copy_(blk.to(pparam.device, pparam.dtype))
            pparam.requires_grad_(False)
    if a.fp16_base:
        for q_ in m.parameters():
            if q_.requires_grad:
                q_.data = q_.data.float()
    lr = a.lr if a.lr != 1e-5 else 1e-4
params = [q for q in m.parameters() if q.requires_grad]
print(f"trainable {sum(q.numel() for q in params) / 1e6:.1f}M of {sum(q.numel() for q in m.parameters()) / 1e6:.1f}M", flush=True)
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0, betas=(0.9, 0.95)) if a.optim == "adamw" else torch.optim.Adafactor(params, lr=lr, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
names = group_names(a.group)
torch.manual_seed(a.seed); HELD = {}
it = mixture(names, seed=a.seed, per_task_cap=a.cap, holdout=a.holdout, held=HELD); PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id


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
    if HELD and not (a.btx or a.btx_adapters) and ((step + 1) % a.eval_every == 0 or step + 1 == a.steps):
        h, hs = held_acc(); log.append({"step": step + 1, "held": round(h, 4), "held_tasks": {k: round(v, 4) for k, v in hs.items()}})
        print(json.dumps(log[-1]), flush=True)
        if h > best[0]: best = (h, step + 1, {k: v.detach().to("cpu", copy=True) for k, v in m.state_dict().items()})
    if PM is not None and a.save_adapter and a.save_every > 0 and (step + 1) % a.save_every == 0 and (step + 1) < a.steps:
        ckpt_dir = f"{a.out}_step{step + 1}"
        PM.save_pretrained(ckpt_dir); tok.save_pretrained(ckpt_dir)
        json.dump(log, open(os.path.join(ckpt_dir, "sft_log.json"), "w"))
        print("saved checkpoint adapter", ckpt_dir, flush=True)
    if time.time() - t0 > a.hours * 3600: print("time limit", flush=True); break
if best[2] is not None:
    print(json.dumps({"best_step": best[1], "best_held": round(best[0], 4)}), flush=True); m.load_state_dict(best[2])
os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
if a.btx_adapters:
    router = {n_: q.detach().cpu() for n_, q in m.named_parameters() if ".router." in n_}
    torch.save({"e2d_btx_adapters": True, "base": base_id, "adapters": adapters, "top_k": a.top_k, "non_ffn_lam": a.btx_lam, "router": router, "log": log}, a.out + ".pt"); print("saved", a.out + ".pt")
elif a.btx:
    router = {n_: q.detach().cpu() for n_, q in m.named_parameters() if ".router." in n_}
    torch.save({"e2d_btx": True, "members": members, "top_k": a.top_k, "router": router, "log": log}, a.out + ".pt"); print("saved", a.out + ".pt")
else:
    if PM is not None and a.save_adapter:
        PM.save_pretrained(a.out); tok.save_pretrained(a.out); json.dump(log, open(os.path.join(a.out, "sft_log.json"), "w")); print("saved adapter", a.out); sys.exit(0)
    if PM is not None: m = PM.merge_and_unload()
    m.config.use_cache = True; m.half().save_pretrained(a.out); tok.save_pretrained(a.out)
    json.dump(log, open(os.path.join(a.out, "sft_log.json"), "w")); print("saved", a.out)
