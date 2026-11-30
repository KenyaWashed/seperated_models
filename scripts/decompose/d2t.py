"""Stage 34: Dense-to-Topology decomposition of a pretrained LLM (zero-shot, no healing).
  python scripts/decompose/d2t.py --model Qwen/Qwen2.5-0.5B --configs "w:0.5,K4:cycle,K8:hypercube,K2:none"
Config syntax: K<k>:<topology>[:rand] (topology split; ':rand' = random split) or w:<frac> (neuron width pruning).
Each config is compared at its MLP keep-fraction; WikiText-2 test perplexity is reported (sliding non-overlapping 512)."""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from e2d.merge import topology  # noqa: E402
from e2d.decompose import calib_stats, importance, decompose, masks_topology, masks_width, apply_masks, hub_dims, rotate_pca  # noqa: E402

p = argparse.ArgumentParser(); p.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
p.add_argument("--configs", default="dense,w:0.5,K4:cycle,K4:cycle:rand,K8:hypercube,K2:none")
p.add_argument("--eval_tokens", type=int, default=32768); p.add_argument("--calib", type=int, default=32)
p.add_argument("--seq", type=int, default=512); p.add_argument("--out", default="results/s34_d2t")
p.add_argument("--threads", type=int, default=4); a = p.parse_args()
torch.set_num_threads(a.threads); os.makedirs(a.out, exist_ok=True)
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
tok = AutoTokenizer.from_pretrained(a.model)
wt = lambda s: load_dataset("Salesforce/wikitext", data_files={s: f"wikitext-2-raw-v1/{s}-*.parquet"}, split=s)
test = torch.tensor(tok("\n\n".join(wt("test")["text"]))["input_ids"][:a.eval_tokens + 1])
tr = torch.tensor(tok("\n\n".join(wt("train")["text"][:20000]))["input_ids"])
cal = [tr[i * a.seq:(i + 1) * a.seq][None] for i in range(a.calib)]
load = lambda: AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).eval()


@torch.no_grad()
def ppl(model):
    n = (len(test) - 1) // a.seq; nll = 0.0
    for i in range(n):
        x = test[i * a.seq:(i + 1) * a.seq][None]; y = test[i * a.seq + 1:(i + 1) * a.seq + 1][None]
        nll += torch.nn.functional.cross_entropy(model(x).logits[0].float(), y[0], reduction="sum").item()
    return math.exp(nll / (n * a.seq))


resf = f"{a.out}/res_{a.model.split('/')[-1]}.json"; res = json.load(open(resf)) if os.path.exists(resf) else {}
model = load(); t = time.time(); IMP = {}
def get_imp(model, rot):  # importance in the original or in the PCA-rotated residual basis (cached)
    if rot not in IMP:
        with torch.no_grad(): IMP[rot] = importance(model, *calib_stats(model, cal))
    return IMP[rot]
mlp_total = sum(m.gate_proj.weight.numel() * 3 for m in [l.mlp for l in model.model.layers])
print(f"MLP params {mlp_total/1e6:.1f}M of {sum(q.numel() for q in model.parameters())/1e6:.1f}M", flush=True)
for c in a.configs.split(","):
    if c in res: continue
    del model; model = load(); t = time.time(); info = {}; rot = c.endswith(":rot"); cc = c[:-4] if rot else c
    if rot:
        with torch.no_grad(): rotate_pca(model, cal[:8])
    if cc != "dense":
        imp = get_imp(model, rot)
        if cc.startswith("w:"): kept = apply_masks(model, masks_width(imp, float(cc[2:])))
        else:
            parts = cc.split(":"); K = int(parts[0][1:]); A = topology(parts[1], K)
            hub = hub_dims(imp, int(next((q[1:] for q in parts[2:] if q.startswith("h")), 0)))
            rD, rI, mass = decompose(imp, K, A, random_split="rand" in parts[2:])
            kept = apply_masks(model, masks_topology(rD, rI, K, A, hub)); info["mass_kept"] = mass
        info["mlp_frac"] = kept / mlp_total
    info["ppl"] = ppl(model); res[c] = info
    print(f"{c}: {info} ({time.time()-t:.0f}s)", flush=True); json.dump(res, open(resf, "w"), indent=1)
print("D2T_DONE")
