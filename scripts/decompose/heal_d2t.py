"""Stage 34b: decompose a SMALL pretrained LLM (<= 0.5B) with Dense-to-Topology or width pruning, then HEAL by
knowledge distillation from the original model. All parameters train, and the MLP masks are enforced on the gradients.
Every config gets the same budget (steps x bs x seq tokens).
  python scripts/decompose/heal_d2t.py --model HuggingFaceTB/SmolLM2-135M --config K4:cycle --steps 300
Config: dense | w:<frac> | K<k>:<topology>[:rand]"""
import argparse, json, math, os, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.merge import topology  # noqa: E402
from e2d.decompose import calib_stats, importance, decompose, masks_topology, masks_width, apply_masks, mlps, hub_dims  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
p.add_argument("--config", default="K4:cycle"); p.add_argument("--steps", type=int, default=300)
p.add_argument("--bs", type=int, default=8); p.add_argument("--seq", type=int, default=256)
p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--calib", type=int, default=32)
p.add_argument("--eval_tokens", type=int, default=32768); p.add_argument("--out", default="results/s34_heal")
p.add_argument("--threads", type=int, default=4); a = p.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(0); os.makedirs(a.out, exist_ok=True)
tag = f"{a.model.split('/')[-1]}_{a.config.replace(':', '-')}"; resf = f"{a.out}/{tag}.json"
if os.path.exists(resf) and "healed_ppl" in json.load(open(resf)): print("done already"); sys.exit()
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
wt = lambda n, s: load_dataset("Salesforce/wikitext", data_files={s: f"wikitext-{n}-raw-v1/{s}-*.parquet"}, split=s)
test = torch.tensor(tok("\n\n".join(wt(2, "test")["text"]))["input_ids"][:a.eval_tokens + 1])
need = a.steps * a.bs * (a.seq + 1) + a.calib * 512
txt, ids = wt(103, "train")["text"], []
for i in range(0, len(txt), 2000):
    ids += tok("".join(txt[i:i + 2000]))["input_ids"]
    if len(ids) >= need: break
del txt; ids = torch.tensor(ids); cal = [ids[i * 512:(i + 1) * 512][None] for i in range(a.calib)]; tr = ids[a.calib * 512:]
load = lambda: AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32)


@torch.no_grad()
def ppl(model, n_tok=None):
    model.eval(); T = 512; t = test if n_tok is None else test[:n_tok + 1]; n = (len(t) - 1) // T; nll = 0.0
    for i in range(n):
        x, y = t[i * T:(i + 1) * T][None], t[i * T + 1:(i + 1) * T + 1]
        nll += F.cross_entropy(model(x).logits[0].float(), y, reduction="sum").item()
    model.train(); return math.exp(nll / (n * T))


S = load(); res = {"model": a.model, "config": a.config, "steps": a.steps, "tokens": a.steps * a.bs * a.seq}
mlp_total = sum(m.gate_proj.weight.numel() * 3 for m in mlps(S)); res["params_total"] = sum(q.numel() for q in S.parameters())
masks = None
if a.config != "dense":
    with torch.no_grad(): ex2, eh2 = calib_stats(S, cal)
    imp = importance(S, ex2, eh2)
    if a.config.startswith("w:"): masks = masks_width(imp, float(a.config[2:]))
    else:
        pr = a.config.split(":"); K = int(pr[0][1:]); A = topology(pr[1], K)
        rD, rI, mass = decompose(imp, K, A, random_split="rand" in pr[2:]); res["mass_kept"] = mass
        masks = masks_topology(rD, rI, K, A, hub_dims(imp, int(next((q[1:] for q in pr[2:] if q.startswith("h")), 0))))
    kept = apply_masks(S, masks); res["mlp_frac"] = kept / mlp_total
    res["params_effective"] = res["params_total"] - (mlp_total - kept); del imp
    for m, mk in zip(mlps(S), masks):
        for w, M in zip((m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight), mk):
            w.register_hook(lambda g, M=M.float().contiguous(): g * M)
res["zeroshot_ppl"] = ppl(S); print(f"{tag}: params {res.get('params_effective', res['params_total'])/1e6:.1f}M zero-shot ppl {res['zeroshot_ppl']:.2f}", flush=True)
Tm = load().eval()
for q in Tm.parameters(): q.requires_grad_(False)
opt = torch.optim.AdamW(S.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
hist, t0 = [], time.time(); S.train()
for step in range(a.steps):
    lr = a.lr * min(1, (step + 1) / 20) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / a.steps)))
    for g_ in opt.param_groups: g_["lr"] = lr
    o = step * a.bs * (a.seq + 1); X = tr[o:o + a.bs * (a.seq + 1)].view(a.bs, a.seq + 1)[:, :-1]
    opt.zero_grad(set_to_none=True); mb = 4  # micro-batches of 4 sequences: caps the vocab-sized logit memory
    for x in X.split(mb):
        with torch.no_grad(): tl = F.log_softmax(Tm(x).logits.float(), -1)
        loss = F.kl_div(F.log_softmax(S(x).logits.float(), -1), tl, log_target=True, reduction="batchmean") / a.seq * len(x) / a.bs
        loss.backward(); del tl
    loss = loss * a.bs / len(x)
    torch.nn.utils.clip_grad_norm_(S.parameters(), 1.0); opt.step()
    if masks is not None and (step + 1) % 50 == 0: apply_masks(S, masks)  # guard against numerical drift
    if (step + 1) % 50 == 0 or step + 1 == a.steps:
        v = ppl(S, 8192); hist.append((step + 1, v)); print(f"  step {step+1} kd {loss.item():.4f} ppl8k {v:.2f} ({time.time()-t0:.0f}s)", flush=True)
        res["hist"] = hist; json.dump(res, open(resf, "w"), indent=1)
if masks is not None: apply_masks(S, masks)
res["healed_ppl"] = ppl(S); res["seconds"] = time.time() - t0
print(f"{tag}: healed ppl {res['healed_ppl']:.2f}", flush=True); json.dump(res, open(resf, "w"), indent=1)
