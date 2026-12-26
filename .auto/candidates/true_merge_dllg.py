"""E2D (Ensemble-to-Dense) on tiny pretrained models: the recipe each autoresearch round changes.

Several tiny models of one family (same tokenizer and shapes) are merged exactly into ONE wider dense model
(e2d/hf_merge.py: block-diagonal weights, concatenated hidden states, per-member RMSNorm, LM head = mean of the
members' heads, so the merged model starts as the logit ensemble), then optionally healed: low-rank connectors let the
members read each other, trained on generic web text with self-distillation to the ensemble (scripts/gpu/heal_hf.py).
The goal is a composed model that matches or beats a dense model of the same size (Qwen2.5-1.5B)."""
MEMBERS = ['Qwen/Qwen2.5-0.5B-Instruct', 'Qwen/Qwen2.5-Coder-0.5B-Instruct', 'cognitivecomputations/Dolphin3.0-Qwen2.5-0.5B']
HEAL = dict(steps=0, kind="cross", r=64, distill=1.0, lr=1e-3, bs=2, T=512, accum=8, data="HuggingFaceFW/fineweb-edu:sample-10BT", hours=7.0, tie=True)
METHOD = "exact_merge_k3_dllg_set_tied  # Instruct, Coder-Instruct, Dolphin3.0 (all SFT'd, same shape and vocab; DLLG 2606.04378 member set)"
