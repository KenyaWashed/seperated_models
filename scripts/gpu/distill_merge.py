"""Verified multi-teacher distillation into a merged E2D model (E2D-1.2B rounds 16-17, Kaggle GPU).

Student = the merged dense model (KnOTS-TIES of the branches, saved by --student). Teachers = the branches themselves
(base + tau_i). Each training item comes from one branch's own task group and is distilled only from that branch, and
only when that teacher answers it correctly ("verified", MOPD-style, arXiv 2606.30406). The student gets a LoRA
(rank 16, all linear layers) that is saved as a peft adapter and added to the merged weights afterwards, so the final
model keeps the base's parameter count.
Losses per item (option scores = summed continuation log-likelihoods, the quantity the evaluation ranks):
  KL(softmax(s_teacher / T) || softmax(s_student / T))                                   answer-option distillation
  + TOK_W * mean KL(p_teacher || p_student) over the gold continuation tokens            small next-token term
  + DEPTH_W * mean_l ||h_s^l - h_t^l||^2 / ||h_t^l||^2  over the --depth layers          Depth-MOPD ("A Fusion of
                                                         Minds", arXiv 2612.28238): distil intermediate layers too
  python scripts/gpu/distill_merge.py --base LiquidAI/LFM2-1.2B --student /kaggle/tmp/knots \
      --adapters ad_reading,ad_knowledge,ad_common [--depth 4,8,12] --out /kaggle/working/adapter_distill_x"""
import argparse, json, math, os, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.task_data import group_names, mixture, as_pairs
from e2d.e2d12b.pipeline import load_branch, tau

p = argparse.ArgumentParser()
p.add_argument("--base", default="LiquidAI/LFM2-1.2B"); p.add_argument("--student", required=True)
p.add_argument("--adapters", required=True, help="branch adapters in the order of --groups")
p.add_argument("--groups", default="reading,knowledge,common"); p.add_argument("--depth", default="", help="layer indices for Depth-MOPD, e.g. 4,8,12")
p.add_argument("--steps", type=int, default=600); p.add_argument("--bs", type=int, default=8); p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--rank", type=int, default=16); p.add_argument("--temp", type=float, default=1.0); p.add_argument("--tok_w", type=float, default=0.1)
p.add_argument("--depth_w", type=float, default=1.0); p.add_argument("--ctx", type=int, default=384); p.add_argument("--hours", type=float, default=4.0)
p.add_argument("--seed", type=int, default=0); p.add_argument("--out", required=True)
a = p.parse_args()
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
dev = "cuda" if torch.cuda.is_available() else "cpu"; GPU = dev == "cuda"; torch.manual_seed(a.seed)  # cpu: smoke tests only
tok = AutoTokenizer.from_pretrained(a.base); PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
groups = a.groups.split(","); depth = [int(x) for x in a.depth.split(",") if x]

teachers = []
with torch.no_grad():
    for d in a.adapters.split(","):
        t = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float16 if GPU else torch.float32).to(dev).eval(); sd = dict(t.named_parameters()); b = load_branch(d)
        for k in b: sd[k].data.add_(tau(b, k).to(dev, sd[k].dtype))
        teachers.append(t)
m = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float16 if GPU else torch.float32).to(dev); m.config.use_cache = False
m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.enable_input_require_grads()
PM = get_peft_model(m, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, target_modules="all-linear", exclude_modules=["lm_head"]))
for n_, q in PM.named_parameters():
    if q.requires_grad: q.data = q.data.float()   # trainable LoRA in fp32, frozen weights in fp16
params = [q for q in PM.parameters() if q.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95)); scaler = torch.amp.GradScaler("cuda", enabled=GPU)
its = [mixture(group_names(g), seed=a.seed + 1) for g in groups]   # one stream per branch; branches round-robin


def batch(pairs):
    seqs, spans = [], []
    for c, e in pairs:
        ci = tok(c)["input_ids"][-a.ctx:]; ei = tok(e, add_special_tokens=False)["input_ids"][:64]
        seqs.append(ci + ei); spans.append((len(ci), len(ei)))
    L = max(map(len, seqs)); x = torch.full((len(seqs), L), PAD, dtype=torch.long); am = torch.zeros_like(x)
    for j, s in enumerate(seqs): x[j, :len(s)] = torch.tensor(s); am[j, :len(s)] = 1
    return x.to(dev), am.to(dev), spans


def scores(model, x, am, spans, hidden):
    """option scores; lm_head only at the continuation positions (full-vocab logits for every position do not fit)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.autocast("cuda", dtype=torch.float16, enabled=GPU):
        o = base.model(input_ids=x, attention_mask=am, output_hidden_states=hidden)
        h = o.last_hidden_state; s, pos_lp = [], []
        for j, (lc, le) in enumerate(spans):
            lp = F.log_softmax(base.lm_head(h[j, lc - 1:lc + le - 1]).float(), -1)
            s.append(lp.gather(-1, x[j, lc:lc + le, None]).sum()); pos_lp.append(lp)
    return torch.stack(s), pos_lp, (o.hidden_states if hidden else None)


cnt = 0; t0 = time.time(); st = {"kl": 0.0, "tok": 0.0, "dep": 0.0, "ver": 0, "seen": 0, "n": 0}; log = []
for step in range(a.steps):
    lr_t = a.lr * min(1, (step + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    for g_ in opt.param_groups: g_["lr"] = lr_t
    used = 0
    while used < a.bs:
        bi = cnt % len(groups); cnt += 1; task, ex = next(its[bi]); pairs, gold = as_pairs(ex); st["seen"] += 1
        x, am, spans = batch(pairs)
        with torch.no_grad():
            s_t, lp_t, h_t = scores(teachers[bi], x, am, spans, bool(depth))
        if int(s_t.argmax()) != gold: continue          # verified: only items the branch teacher answers correctly
        s_s, lp_s, h_s = scores(PM, x, am, spans, bool(depth))
        q_t = F.softmax(s_t / a.temp, -1); kl = (q_t * (q_t.clamp_min(1e-12).log() - F.log_softmax(s_s / a.temp, -1))).sum()
        pt = lp_t[gold].exp(); tk = (pt * (lp_t[gold] - lp_s[gold])).sum(-1).mean()
        loss = kl + a.tok_w * tk; dep = torch.zeros((), device=dev)
        if depth:
            msk = am.bool()
            for l in depth:
                ht, hs = h_t[l].float()[msk], h_s[l].float()[msk]
                dep = dep + ((hs - ht).pow(2).sum(-1) / ht.pow(2).sum(-1).clamp_min(1e-6)).mean() / len(depth)
            loss = loss + a.depth_w * dep
        scaler.scale(loss / a.bs).backward(); used += 1
        st["kl"] += kl.item(); st["tok"] += tk.item(); st["dep"] += dep.item(); st["ver"] += 1
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); st["n"] += 1
    if (step + 1) % 25 == 0 or step + 1 == a.steps:
        k = max(1, st["ver"]); r = {"step": step + 1, "kl": round(st["kl"] / k, 4), "tok": round(st["tok"] / k, 4), "depth": round(st["dep"] / k, 4),
                                    "verified_frac": round(st["ver"] / max(1, st["seen"]), 3), "sec": int(time.time() - t0)}
        print(json.dumps(r), flush=True); log.append(r); st = {"kl": 0.0, "tok": 0.0, "dep": 0.0, "ver": 0, "seen": 0, "n": 0}
    if time.time() - t0 > a.hours * 3600: print("time limit", flush=True); break
os.makedirs(a.out, exist_ok=True); PM.save_pretrained(a.out); json.dump({"args": vars(a), "log": log}, open(os.path.join(a.out, "distill_log.json"), "w"))
print("saved adapter", a.out, flush=True)
