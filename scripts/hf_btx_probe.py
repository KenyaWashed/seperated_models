"""CPU probe: are Qwen2.5-0.5B family members compatible under BTX averaging? LM loss (nats/token) on WikiText-103
test and on Python stdlib code, for each member, the full weight soup, and the zero-router BTX (mean of all MLPs)."""
import glob, json, sys, os, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from e2d.hf_btx import build_btx
torch.set_num_threads(4)
NAMES = sys.argv[1].split(","); N, L = int(os.environ.get("NWIN", 24)), 512
tok = AutoTokenizer.from_pretrained(NAMES[0])
wt = "\n".join(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")["text"])
code = "\n".join(open(f).read() for f in sorted(glob.glob("/usr/lib/python3.13/json/*.py") + glob.glob("/usr/lib/python3.13/email/*.py")))
def wins(t):
    ids = tok(t[:2_000_000])["input_ids"]; step = len(ids) // N
    return torch.tensor([ids[i * step:i * step + L] for i in range(N)])
D = {"wikitext": wins(wt), "code": wins(code)}
@torch.no_grad()
def loss(m, x): return sum(m(x[i:i + 4], labels=x[i:i + 4]).loss.item() for i in range(0, len(x), 4)) / (len(x) // 4)
res = {}
def run(name, m):
    m.eval(); res[name] = {k: round(loss(m, x), 4) for k, x in D.items()}; print(name, res[name], flush=True); del m
for n in NAMES: run(n.split("/")[-1], AutoModelForCausalLM.from_pretrained(n, dtype=torch.float32))
run("soup", build_btx(NAMES, soup_mlp=True))
run("btx_uniform", build_btx(NAMES))
json.dump(res, open(sys.argv[2], "w"), indent=1)
