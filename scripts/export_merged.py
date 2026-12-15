"""Export a task-arithmetic merge as a plain Hugging Face model directory (what the model card's repo would hold).
  python scripts/export_merged.py --base LiquidAI/LFM2.5-1.2B-Base \
      --experts out/x_reading,out/x_knowledge,out/x_common --lam 0.5 --out out/E2D-LFM2.5-1.2B-TA
The result loads with AutoModelForCausalLM.from_pretrained(out) and has exactly the base's parameter count."""
import argparse, os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from e2d.hf_btx import build_btx
p = argparse.ArgumentParser(); p.add_argument("--base", required=True); p.add_argument("--experts", required=True)
p.add_argument("--lam", type=float, default=0.5); p.add_argument("--out", required=True); p.add_argument("--dtype", default="bf16")
a = p.parse_args()
from transformers import AutoTokenizer
m = build_btx(a.experts.split(","), ta_base=a.base, lam=a.lam, dtype=torch.bfloat16 if a.dtype == "bf16" else torch.float32)
m.save_pretrained(a.out); AutoTokenizer.from_pretrained(a.base).save_pretrained(a.out)
print("saved", a.out, sum(q.numel() for q in m.parameters()) / 1e9, "B params")
