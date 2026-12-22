"""E2D-1.2B pipeline: compose independently trained task branches of LFM2-1.2B into ONE dense model of the base's size.

Branches are LoRA adapters (peft) trained separately (scripts/gpu/task_sft.py --lora R --save_adapter). Each adapter
gives a task vector tau_i = scale * B_i @ A_i on every adapted Linear. `merge()` turns the base and the task vectors
into dense weights; it is the part each autoresearch round changes. Everything works per weight matrix, so memory
stays at one base model plus one matrix per branch.

Modular addition (after arXiv 2612.04365): KnOTS-TIES over FOUR branches, the three task branches plus a separately
trained branch on program-written deduction problems (e2d/deduction.py; kernel e2d12b-xded, adapter_deduction). The
existing branches are not retrained."""
import json, os, re
import torch

METHOD = "knots_ties_4branch_deduction"
LAM = 1.0
TRIM = 0.2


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


def _ties(cs):
    """TIES on aligned coefficients: trim to the top TRIM fraction per task, elect sign by mass, disjoint mean."""
    out = []
    for c in cs:
        a = c.abs(); thr = a.flatten().kthvalue(max(1, int((1 - TRIM) * a.numel()))).values; out.append(c * (a >= thr))
    T = torch.stack(out); sign = torch.sign(T.sum(0)); agree = (torch.sign(T) == sign) & (T != 0)
    return (T * agree).sum(0) / agree.sum(0).clamp(min=1)


def merge(W, taus, key, _branches=None):
    """KnOTS (arXiv 2410.19735): put the branches' updates in one shared basis via the SVD of their concatenation
    [tau_1 ... tau_k] = U S [V_1^T ... V_k^T]; merge the per-branch coefficients S V_i^T with TIES; W + LAM * U @ merged."""
    if len(taus) == 1 or W.dim() != 2: return W + 0.5 * sum(taus)
    M = torch.cat(taus, dim=1)                       # out x (k * in)
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    r = int((S > S[0] * 1e-6).sum()); U, S, Vh = U[:, :r], S[:r], Vh[:r]
    n = W.shape[1]; coef = [(S[:, None] * Vh[:, i * n:(i + 1) * n]) for i in range(len(taus))]
    return W + LAM * U @ _ties(coef)


@torch.no_grad()
def build(base_id, adapter_dirs, dtype=torch.float32):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype)
    import glob
    hits = glob.glob("/kaggle/input/**/adapter_deduction/adapter_config.json", recursive=True)
    if not hits: raise FileNotFoundError("adapter_deduction")
    branches = [load_branch(d) for d in adapter_dirs] + [load_branch(os.path.dirname(hits[0]))]
    keys = sorted(set().union(*[b.keys() for b in branches]))
    sd = dict(m.named_parameters())
    for k in keys:
        if k not in sd: raise KeyError(f"adapter key {k} not in the base model")
        W = sd[k].data.float()
        sd[k].data.copy_(merge(W, [tau(b, k) for b in branches if k in b], k).to(sd[k].dtype))
    return m.eval()
