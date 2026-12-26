"""E2D (Ensemble-to-Dense) on tiny pretrained models: the recipe each autoresearch round changes.

Several tiny models of one family (same tokenizer and shapes) are merged exactly into ONE wider dense model
(e2d/hf_merge.py: block-diagonal weights, concatenated hidden states, per-member RMSNorm, LM head = mean of the
members' heads, so the merged model starts as the logit ensemble), then optionally healed: low-rank connectors let the
members read each other, trained on generic web text with self-distillation to the ensemble (scripts/gpu/heal_hf.py).
The goal is a composed model that matches or beats a dense model of the same size (Qwen2.5-1.5B)."""
MEMBERS = ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B"]
HEAL = dict(steps=800, kind="star", r=64, layers="16,18,20,22", distill=1.0, target="minCE", distill_decay=True, tie=True, lr=1e-3, bs=1, T=512, accum=16, data="HuggingFaceFW/fineweb-edu:sample-10BT", hours=4.0)
METHOD = "k2_instruct_hub_star_top4layers_minCE_tied  # connectors only at the top layers (toy-scale: strong members only need top links)"
