"""Training data for task-specialised experts, in EXACTLY the 0-shot templates of scripts/gpu/evaluate.py (train splits
only; evaluation uses validation/test). Each example is (context, [continuations], gold index)."""
import random, re

GROUPS = {"reading": ["boolq"], "knowledge": ["arc", "obqa", "sciq", "mmlu_aux"], "common": ["winogrande", "hellaswag"]}


def _hs_pre(s): return re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace("  ", " ")


def load(name, limit=None):
    from datasets import load_dataset
    out = []
    if name == "boolq":
        for ex in load_dataset("google/boolq", split="train"):
            out.append((f"{ex['passage']}\nQuestion: {ex['question']}?\nAnswer:", [" no", " yes"], int(ex["answer"])))
    elif name == "arc":
        for cfg in ("ARC-Easy", "ARC-Challenge"):
            for ex in load_dataset("allenai/ai2_arc", cfg, split="train"):
                if ex["answerKey"] not in ex["choices"]["label"]: continue
                out.append((f"Question: {ex['question']}\nAnswer:", [" " + t for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])))
    elif name == "obqa":
        for ex in load_dataset("allenai/openbookqa", "main", split="train"):
            out.append((f"Question: {ex['question_stem']}\nAnswer:", [" " + t for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])))
    elif name == "sciq":
        for ex in load_dataset("allenai/sciq", split="train"):
            opts = [ex["correct_answer"], ex["distractor1"], ex["distractor2"], ex["distractor3"]]; perm = list(range(4)); random.Random(len(out)).shuffle(perm)
            out.append((f"Question: {ex['question']}\nAnswer:", [" " + opts[i] for i in perm], perm.index(0)))
    elif name == "mmlu_aux":
        for ex in load_dataset("cais/mmlu", "auxiliary_train", split="train"):
            ex = ex.get("train", ex)  # some versions nest the fields under "train"
            out.append((f"{ex['question'].strip()}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", ex["choices"])) + "Answer:",
                        [" A", " B", " C", " D"], int(ex["answer"])))
    elif name == "winogrande":  # partial scoring: the option is part of the context, the continuation is fixed
        for ex in load_dataset("allenai/winogrande", "winogrande_xl", split="train"):
            i = ex["sentence"].index("_"); after = " " + ex["sentence"][i + 1:].strip()
            out.append(([ex["sentence"][:i] + o for o in (ex["option1"], ex["option2"])], after, int(ex["answer"]) - 1))
    elif name == "hellaswag":
        for ex in load_dataset("Rowan/hellaswag", split="train"):
            ctx = _hs_pre(ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize())
            out.append((ctx, [" " + _hs_pre(e) for e in ex["endings"]], int(ex["label"])))
    random.Random(0).shuffle(out)
    return out[:limit] if limit else out


def as_pairs(ex):
    """-> list of (context, continuation) for every option, gold."""
    c, conts, g = ex
    if isinstance(c, list): return [(ci, conts) for ci in c], g  # winogrande: contexts vary, continuation fixed
    return [(c, e) for e in conts], g


def mixture(names, seed=0, per_task_cap=None):
    """Round-robin over tasks so small tasks are not drowned (each task cycles independently)."""
    data = {n: load(n, per_task_cap) for n in names}; rng = random.Random(seed); idx = {n: 0 for n in names}
    while True:
        n = rng.choice(names); D = data[n]; ex = D[idx[n] % len(D)]; idx[n] += 1
        yield n, ex
