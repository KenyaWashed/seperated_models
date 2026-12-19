"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Current method (round 15): KnOTS-TIES with activation-aware trimming. As KnOTS-TIES (arXiv 2410.19735), but the TIES
trim step ranks each branch's aligned coefficient c[k, j] by the Wanda saliency |c[k, j]| * sqrt(E_i[x_j^2])
(arXiv 2306.11695), where E_i is the second moment of the layer's input feature j on branch i's own train-split inputs
(base model, no labels). Sign election and the disjoint mean are unchanged."""
import json, os, re
import torch

METHOD = "knots_ties_activation_aware_trim"
LAM = 1.0
TRIM = 0.2
N_PER, CTX = 64, 256   # train-split inputs per branch task for the activation statistics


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


def _ties(cs, sal=None):
    """TIES on aligned coefficients: trim to the top TRIM fraction per task (ranked by |c| * sal_i, the activation
    saliency of each input column, when given), elect sign by mass, disjoint mean."""
    out = []
    for i, c in enumerate(cs):
        a = c.abs() if sal is None else c.abs() * sal[i][None, :]
        thr = a.flatten().kthvalue(max(1, int((1 - TRIM) * a.numel()))).values; out.append(c * (a >= thr))
    T = torch.stack(out); sign = torch.sign(T.sum(0)); agree = (torch.sign(T) == sign) & (T != 0)
    return (T * agree).sum(0) / agree.sum(0).clamp(min=1)


def _task_inputs():
    """Unlabelled inputs per branch task, from TRAIN splits (no labels, no evaluation items)."""
    from datasets import load_dataset
    r = [f"{e['passage']}\nQuestion: {e['question']}?\nAnswer:" for e in load_dataset("google/boolq", split="train").select(range(N_PER))]
    k = [f"Question: {e['question']}\nAnswer:" for e in load_dataset("allenai/ai2_arc", "ARC-Easy", split="train").select(range(N_PER))]
    c = [e["sentence"].replace("_", e["option1"]) for e in load_dataset("allenai/winogrande", "winogrande_xl", split="train").select(range(N_PER))]
    return [r, k, c]   # same order as the branches: reading, knowledge, common


@torch.no_grad()
def input_saliency(m, base_id, mods):
    """Per task i, per Linear: sqrt(E[x_j^2]) of the layer inputs on the base model."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_id); out = []
    for xs in _task_inputs():
        acc = {}
        def hook(name):
            def f(mod, inp, outp):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float(); acc[name] = acc.get(name, 0) + x.pow(2).sum(0)
            return f
        hs = [m.get_submodule(nm).register_forward_hook(hook(nm)) for nm in mods]; tokens = 0
        for x in xs:
            ids = torch.tensor([tok(x)["input_ids"][-CTX:]]); tokens += ids.shape[1]; m(input_ids=ids)
        for h in hs: h.remove()
        out.append({k: (v / tokens).sqrt() for k, v in acc.items()})
    return out


def merge(W, taus, key, sal=None):
    """KnOTS (arXiv 2410.19735): put the branches' updates in one shared basis via the SVD of their concatenation
    [tau_1 ... tau_k] = U S [V_1^T ... V_k^T]; merge the per-branch coefficients S V_i^T with TIES; W + LAM * U @ merged."""
    if len(taus) == 1 or W.dim() != 2: return W + 0.5 * sum(taus)
    M = torch.cat(taus, dim=1)                       # out x (k * in)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    r = int((S > S[0] * 1e-6).sum()); U, S, Vh = U[:, :r], S[:r], Vh[:r]
    n = W.shape[1]; coef = [(S[:, None] * Vh[:, i * n:(i + 1) * n]) for i in range(len(taus))]
    return W + LAM * U @ _ties(coef, sal)


@torch.no_grad()
def build(base_id, adapter_dirs, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
    branches = [load_branch(d) for d in adapter_dirs]
    keys = sorted(set().union(*[b.keys() for b in branches]))
    sd = dict(m.named_parameters())
    for k in keys:
        if k not in sd: raise KeyError(f"adapter key {k} not in the base model")
    E = input_saliency(m, base_id, [k[:-len(".weight")] for k in keys])
    for k in keys:
        W = sd[k].data.float(); ib = [i for i, b in enumerate(branches) if k in b]
        sal = [E[i][k[:-7]] for i in ib] if len(ib) == len(E) and all(k[:-7] in E[i] for i in ib) else None
        sd[k].data.copy_(merge(W, [tau(branches[i], k) for i in ib], k, sal).to(sd[k].dtype))
    return m.eval()
