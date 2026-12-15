---
license: other
license_name: lfm1.0
base_model: LiquidAI/LFM2.5-1.2B-Base
library_name: transformers
pipeline_tag: text-generation
language: [en]
tags: [model-merging, task-arithmetic, lora, e2d, small-language-model, lfm2]
model-index:
  - name: E2D-LFM2.5-1.2B-TA
    results:
      - task: {type: multiple-choice, name: ARC-Challenge}
        dataset: {type: allenai/ai2_arc, name: ARC-Challenge, config: ARC-Challenge, split: test}
        metrics: [{type: acc_norm, value: 67.1, name: "acc_norm, 0-shot log-likelihood, 1,172 items", verified: false}]
      - task: {type: multiple-choice, name: ARC-Easy}
        dataset: {type: allenai/ai2_arc, name: ARC-Easy, config: ARC-Easy, split: test}
        metrics: [{type: accuracy, value: 87.8, name: "acc, 0-shot, 2,000 items", verified: false}]
      - task: {type: multiple-choice, name: WinoGrande}
        dataset: {type: allenai/winogrande, name: WinoGrande, config: winogrande_xl, split: validation}
        metrics: [{type: accuracy, value: 68.0, name: "acc, partial scoring, 1,267 items", verified: false}]
      - task: {type: multiple-choice, name: BoolQ}
        dataset: {type: google/boolq, name: BoolQ, split: validation}
        metrics: [{type: accuracy, value: 84.5, name: "acc, 0-shot, 2,000 items", verified: false}]
      - task: {type: multiple-choice, name: MMLU}
        dataset: {type: cais/mmlu, name: MMLU, config: all, split: test}
        metrics: [{type: accuracy, value: 57.9, name: "acc, 0-shot letter scoring, 2,000 random items (seed 0)", verified: false}]
      - task: {type: multiple-choice, name: HellaSwag}
        dataset: {type: Rowan/hellaswag, name: HellaSwag, split: validation}
        metrics: [{type: acc_norm, value: 57.0, name: "acc_norm, 0-shot, 2,000 items", verified: false}]
---

# E2D-LFM2.5-1.2B-TA: task experts merged into one 1.17B model

**DRAFT, not published.** One dense 1.17B model built by merging three task experts into LFM2.5-1.2B-Base. Under the
same zero-shot protocol it leads HRM-Text-1B (1.18B) on five of six benchmarks; BoolQ is still 1.6 points behind.

[Code (GitHub)](https://github.com/KenyaWashed/seperated_models) ·
[Paper (PDF)](https://github.com/KenyaWashed/seperated_models/blob/ccr-930d032e-oleun3/paper/main.pdf) ·
[Vietnamese paper](https://github.com/KenyaWashed/seperated_models/blob/ccr-930d032e-oleun3/paper_vi/main.pdf) ·
[Reproduction notes](https://github.com/KenyaWashed/seperated_models/blob/ccr-930d032e-oleun3/REPRODUCE.md)

### Motivation

This model comes out of E2D (Ensemble-to-Dense), a study of composing independently trained language models into one
dense network and of how the wiring between them matters. The question here is narrower: can separately trained task
experts, merged with no extra parameters, beat a dedicated small model of the same size? Each expert sees only its own
task group, so experts can be trained in parallel on small GPUs and composed afterwards.

### How it works

1. **Experts.** Three LoRA fine-tunes (rank 64, 1,500 steps, merged back into full weights) of LFM2.5-1.2B-Base, one per
   task group, trained on training splits only:
   - reading: BoolQ
   - knowledge: ARC, OpenBookQA, SciQ, MMLU auxiliary train
   - commonsense: WinoGrande, HellaSwag

   The loss is multiple-choice cross-entropy over the options' log-likelihoods (the quantity the benchmarks rank).
2. **Merge.** Task arithmetic: θ = θ_base + 0.5 · Σ_i (θ_i − θ_base). The result has exactly the base's parameter count.
3. **Selection and checking.** The merge weight was chosen on items 0–499 of each benchmark, then checked on items
   500–999 and 1,000–1,999, which were not used for any choice.

### Results

Pooled over every item evaluated (n-weighted; up to 2,000 per task), zero-shot log-likelihood:

| Model | Params | ARC-C | ARC-E | WinoGrande | BoolQ | MMLU | HellaSwag | Mean |
|---|---|---|---|---|---|---|---|---|
| HRM-Text-1B | 1.18B | 46.1 | 69.7 | 53.1 | **86.1** | 55.9 | 41.1 | 58.7 |
| LFM2.5-1.2B-Base (parent)* | 1.17B | 50.3 | 77.1 | 58.8 | 72.0 | 54.6 | 51.5 | 60.7 |
| **E2D-LFM2.5-1.2B-TA** | 1.17B | **67.1** | **87.8** | **68.0** | 84.5 | **57.9** | **57.0** | **70.4** |

\*Parent model: items 0–999 only.

### Requirements

- Python 3.10 or newer
- PyTorch 2.4 or newer (CUDA optional; CPU works for inference and evaluation)

```bash
pip install --upgrade pip
pip install torch "transformers>=5.24" datasets peft
git clone -b ccr-930d032e-oleun3 https://github.com/KenyaWashed/seperated_models
cd seperated_models
```

### Use the model

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("KenyaWashed/E2D-LFM2.5-1.2B-TA")
model = AutoModelForCausalLM.from_pretrained("KenyaWashed/E2D-LFM2.5-1.2B-TA", torch_dtype="auto")
prompt = "Question: Which gas do plants absorb from the air for photosynthesis?\nAnswer:"
out = model.generate(**tok(prompt, return_tensors="pt"), max_new_tokens=16)
print(tok.decode(out[0], skip_special_tokens=True))
```

It is a base-style model tuned for multiple-choice scoring, not a chat model.

## Reproduce

### 1. Train the three experts (one T4 GPU each, or sequentially)

```bash
for g in reading knowledge common; do
  python scripts/gpu/task_sft.py --base LiquidAI/LFM2.5-1.2B-Base --group $g \
      --steps 1500 --lora 64 --out out/x_$g
done
```

### 2. Merge

```bash
python scripts/export_merged.py --base LiquidAI/LFM2.5-1.2B-Base \
    --experts out/x_reading,out/x_knowledge,out/x_common --lam 0.5 --out out/E2D-LFM2.5-1.2B-TA
```

### 3. Evaluate

```bash
# selection split (items 0-499), then the two checking splits
python scripts/gpu/evaluate.py out/E2D-LFM2.5-1.2B-TA --limit 500 --mmlu_n 500 \
    --tasks arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag
python scripts/gpu/evaluate.py out/E2D-LFM2.5-1.2B-TA --offset 500 --limit 500 --mmlu_n 500 \
    --tasks arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag
python scripts/gpu/evaluate.py out/E2D-LFM2.5-1.2B-TA --offset 1000 --limit 1000 --mmlu_n 1000 \
    --tasks arc_challenge,arc_easy,winogrande,boolq,mmlu,hellaswag
```

MMLU is scored on a seed-0 random sample of the full test set, because the first N items cover only four subjects.

*Runtime:* the original run (three experts trained, six merges evaluated) took about 7.5 hours on Kaggle 2×T4.

### Limitations

- The experts were trained on the training splits of these benchmarks; HRM-Text-1B was not tuned on them.
- The parameter margin over HRM-Text-1B is only 10M (1.17B vs 1.18B).
- Most of the strength comes from the parent model; the merge adds 3 to 16 points per task.
- BoolQ is 1.6 points behind HRM-Text-1B pooled (about 1.5 standard errors).
- Only multiple-choice scoring was evaluated; generation quality was not.

## Reference

```bibtex
@misc{tran2026e2d,
  title  = {Ensemble to Dense: Composing Independently Trained Language Models, with an Empirical Degree Rule},
  author = {Tran, Duy Khang},
  year   = {2026},
  url    = {https://github.com/KenyaWashed/seperated_models}
}
```
