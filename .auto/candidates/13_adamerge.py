"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (round 13): layer-wise learned merge coefficients (AdaMerging, arXiv 2310.02575, supervised variant).
    W = W_base + sum_i lam[i, layer] * tau_i, one coefficient per branch and layer, initialised at TA (0.5) and fitted by
    choice-level cross-entropy on train-split items with the branches kept low-rank; then folded into dense weights."""
import json, os, re
import torch

METHOD = "layerwise_learned_coefficients"
LAM = 0.5
N_FIT, FIT_ACC, FIT_LR, FIT_CTX = 40, 4, 0.05, 384  # 40 train items per task, 4 items per step


def load_branch(adapter_dir):
    """peft adapter dir -> {base weight key: (A [r,in], B [out,r], scale)}."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = cfg["lora_alpha"] / cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    out = {}
    for k, v in sd.items():
        if ".lora_A." not in k: continue
        mod = re.sub(r"^base_model\.model\.", "", k.split(".lora_A.")[0])
        out[mod + ".weight"] = (v.float(), sd[k.replace(".lora_A.", ".lora_B.")].float(), scale)
    return out


def tau(branch, key):
    A, B, s = branch[key]
    return s * (B @ A)


def merge(W, taus, key):
    """Fallback (keys without a learned coefficient): task arithmetic."""
    return W + LAM * sum(taus)


def _layer(key):
    m = re.search(r"layers\.(\d+)\.", key); return int(m[1]) if m else -1


def _items(seed=0):
    """Labelled multiple-choice items from the branches' TRAIN splits (never the evaluation pools), same templates as
    the evaluation: (contexts, continuations, gold)."""
    import random
    from datasets import load_dataset
    out = []
    for e in load_dataset("google/boolq", split="train").select(range(N_FIT)):
        out.append(([f"{e['passage']}\nQuestion: {e['question']}?\nAnswer:"] * 2, [" no", " yes"], int(e["answer"])))
    for e in load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(N_FIT)):
        if e["answerKey"] in e["choices"]["label"]:
            out.append(([f"Question: {e['question']}\nAnswer:"] * len(e["choices"]["text"]), [" " + t for t in e["choices"]["text"]],
                        e["choices"]["label"].index(e["answerKey"])))
    for e in load_dataset("allenai/winogrande", "winogrande_xl", split="train").select(range(N_FIT)):
        i = e["sentence"].index("_"); after = " " + e["sentence"][i + 1:].strip()
        out.append(([e["sentence"][:i] + o for o in (e["option1"], e["option2"])], [after, after], int(e["answer"]) - 1))
    random.Random(seed).shuffle(out); return out


class _Factored(torch.nn.Module):
    """y = W0 x + sum_t lam[t, layer] * s_t * B_t (A_t x): the merged layer with branches kept low-rank (cheap backward)."""
    def __init__(self, lin, AB, lam, l):
        super().__init__(); self.lin, self.AB, self.lam, self.l = lin, AB, lam, l

    def forward(self, x):
        y = self.lin(x)
        for t, (A, B, s) in self.AB:
            y = y + (self.lam[t, self.l] * s) * ((x @ A.t()) @ B.t())
        return y


def fit_coefficients(m, base_id, branches, keys):
    """AdaMerging (Yang et al., ICLR 2024, arXiv 2310.02575), supervised variant: learn one coefficient per branch and
    layer by minimising the choice-level cross-entropy of the merged model on train-split items; init = TA (LAM)."""
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_id)
    nl = 1 + max(_layer(k) for k in keys)
    lam = torch.nn.Parameter(torch.full((len(branches), nl + 1), LAM))  # last column: keys outside model.layers
    for q in m.parameters(): q.requires_grad_(False)  # before the swap: lam becomes a registered parameter
    mods = dict(m.named_modules()); swapped = []
    for k in keys:
        name = k[:-len(".weight")]; parent, child = name.rsplit(".", 1)
        AB = [(t, b[k]) for t, b in enumerate(branches) if k in b]
        setattr(mods[parent], child, _Factored(mods[name], AB, lam, _layer(k))); swapped.append((parent, child, mods[name]))
    opt = torch.optim.Adam([lam], lr=FIT_LR); items = _items()
    torch.set_grad_enabled(True); m.train()
    for step, (ctxs, conts, gold) in enumerate(items):
        seqs, spans = [], []
        for c, e in zip(ctxs, conts):
            ci = tok(c)["input_ids"][-FIT_CTX:]; ei = tok(e, add_special_tokens=False)["input_ids"][:32]
            seqs.append(ci + ei); spans.append((len(ci), len(ei)))
        L = max(map(len, seqs)); x = torch.zeros((len(seqs), L), dtype=torch.long); am = torch.zeros_like(x)
        for j, sq in enumerate(seqs): x[j, :len(sq)] = torch.tensor(sq); am[j, :len(sq)] = 1
        lg = m(input_ids=x, attention_mask=am).logits.float()
        sc = torch.stack([F.log_softmax(lg[j, lc - 1:lc + le - 1], -1).gather(-1, x[j, lc:lc + le, None]).sum() for j, (lc, le) in enumerate(spans)])
        loss = F.cross_entropy(sc[None], torch.tensor([gold])) / FIT_ACC
        loss.backward()
        if (step + 1) % FIT_ACC == 0:
            opt.step(); opt.zero_grad(set_to_none=True)
            with torch.no_grad(): lam.clamp_(0.0, 1.5)
        if (step + 1) % 24 == 0: print("fit step", step + 1, "lam mean per branch", [round(v, 3) for v in lam.mean(1).tolist()], flush=True)
    torch.set_grad_enabled(False); m.eval()
    for parent, child, lin in swapped: setattr(mods[parent], child, lin)
    print("LAMBDA", json.dumps([[round(v, 3) for v in r] for r in lam.tolist()]), flush=True)
    return lam.detach()


@torch.no_grad()
def build(base_id, adapter_dirs, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
    branches = [load_branch(d) for d in adapter_dirs]
    keys = sorted(set().union(*[b.keys() for b in branches]))
    sd = dict(m.named_parameters())
    for k in keys:
        if k not in sd: raise KeyError(f"adapter key {k} not in the base model")
    lam = fit_coefficients(m, base_id, branches, keys)
    sd = dict(m.named_parameters())
    for k in keys:
        W = sd[k].data.float(); l = _layer(k)
        sd[k].data.copy_((W + sum(lam[t, l] * tau(b, k) for t, b in enumerate(branches) if k in b)).to(sd[k].dtype))
    return m.eval()
