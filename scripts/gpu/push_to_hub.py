"""Push a trained E2D checkpoint (+ code + eval results + model card) to the HuggingFace Hub.
Token: set HF_TOKEN (Kaggle: Add-ons > Secrets; Colab: the key icon > HF_TOKEN). Never paste it into code.
  python scripts/gpu/push_to_hub.py merged/cross.pt --repo <your-username>/e2d-gpt2s [--public]
"""
import argparse, json, os, shutil, sys, tempfile
import torch
from huggingface_hub import HfApi
from safetensors.torch import save_file

p = argparse.ArgumentParser(); p.add_argument("ckpt"); p.add_argument("--repo", required=True)
p.add_argument("--public", action="store_true"); a = p.parse_args()
ck = torch.load(a.ckpt, map_location="cpu"); root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
ev = os.path.splitext(a.ckpt)[0] + ".eval.json"; ev = json.load(open(ev)) if os.path.exists(ev) else {}
with tempfile.TemporaryDirectory() as d:
    save_file({k: v.contiguous() for k, v in ck["state"].items()}, f"{d}/model.safetensors")
    json.dump({"architecture": "E2D-GroupedGPT", **ck["cfg"], "mode": ck.get("mode"), "tokens": ck.get("tokens")}, open(f"{d}/config.json", "w"), indent=1)
    shutil.copytree(os.path.join(root, "e2d"), f"{d}/e2d", ignore=shutil.ignore_patterns("__pycache__"))
    if ev: json.dump(ev, open(f"{d}/eval_results.json", "w"), indent=1)
    rows = "\n".join(f"| {k} | {v:.4f} |" for k, v in ev.items() if isinstance(v, float))
    open(f"{d}/README.md", "w").write(f"""---
license: mit
tags: [e2d, ensemble-to-dense, model-merging, gpt]
datasets: [HuggingFaceFW/fineweb-edu]
---
# {a.repo.split('/')[-1]}

An **Ensemble-to-Dense (E2D)** language model: {ck['cfg']['G']} small GPTs (width {ck['cfg']['d']}) were trained
completely independently on disjoint FineWeb-Edu shards, merged *exactly* into one width-{ck['cfg']['G']*ck['cfg']['d']} GPT
(= their logit ensemble at initialisation), and healed (`{ck.get('mode')}` mode).

| metric | value |
|---|---|
{rows}

```python
import json, torch; from safetensors.torch import load_file; from e2d import GPT
cfg = json.load(open("config.json")); m = GPT(**{{k: cfg[k] for k in ("G", "d", "L", "h", "V", "T")}})
m.load_state_dict(load_file("model.safetensors")); logits = m(torch.tensor([[50256]]))
```
Tokenizer: GPT-2 BPE (`openai-community/gpt2`).
""")
    api = HfApi(); api.create_repo(a.repo, private=not a.public, exist_ok=True)
    api.upload_folder(folder_path=d, repo_id=a.repo, commit_message="Upload E2D model")
print("pushed to https://huggingface.co/" + a.repo)
