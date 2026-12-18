"""Training data for task-specialised experts, in EXACTLY the 0-shot templates of scripts/gpu/evaluate.py (train splits
only; evaluation uses validation/test). Each example is (context, [continuations], gold index)."""
import random, re

GROUPS = {"reading": ["boolq"], "reading_np": ["boolq", "boolq_np"], "knowledge": ["arc", "obqa", "sciq", "mmlu_aux"], "common": ["winogrande", "hellaswag"],
          # held-out ("_x") groups: NO evaluated benchmark (nor mmlu_aux, which contains ARC/OBQA/RACE) in training
          "reading_x": ["race"], "knowledge_x": ["sciq", "obqa", "qasc"], "common_x": ["csqa", "siqa"],
          # MMLU expert: auxiliary train + MMLU's own validation/dev splits (evaluation uses the TEST split)
          "mmlu": ["mmlu_aux", "mmlu_val"],
          # Disjoint scaling-probe groups for K in {2, 3, 4, 6, 8}
          "k2_rc": ["boolq", "winogrande", "hellaswag"], "k2_know": ["arc", "obqa", "sciq", "mmlu_aux"],
          "k4_sci": ["arc", "obqa", "sciq"], "k4_mmlu": ["mmlu_aux"],
          "k6_arc": ["arc"], "k6_obqa_sciq": ["obqa", "sciq"], "k6_wg": ["winogrande"], "k6_hs": ["hellaswag"],
          "k8_arce": ["arc_easy"], "k8_arcc": ["arc_challenge"], "k8_obqa": ["obqa"], "k8_sciq": ["sciq"],
          "boolq_np": ["boolq_np"], "qasc": ["qasc"], "csqa": ["csqa"]}


def group_names(g):
    """'all' -> the in-distribution groups, 'all_x' -> the held-out groups, else one group."""
    if g.startswith("all"):
        sfx = g[3:]
        base_keys = ("reading", "knowledge", "common") if sfx == "" else ("reading_x", "knowledge_x", "common_x")
        return sum((GROUPS[k] for k in base_keys), [])
    return GROUPS[g]


def _hs_pre(s): return re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace("  ", " ")


def load(name, limit=None):
    from datasets import load_dataset
    out = []
    if name == "boolq":
        for ex in load_dataset("google/boolq", split="train"):
            out.append((f"{ex['passage']}\nQuestion: {ex['question']}?\nAnswer:", [" no", " yes"], int(ex["answer"])))
    elif name == "boolq_np":  # natural perturbations of BoolQ TRAIN questions (Khashabi et al. 2020); no overlap with BoolQ validation
        for ex in load_dataset("tasksource/boolq-natural-perturbations", split="train"):
            out.append((f"{ex['passage']}\nQuestion: {ex['question'].rstrip('?')}?\nAnswer:", [" no", " yes"], int(ex["hard_label"] == "True")))
    elif name in ("arc", "arc_val", "arc_easy", "arc_challenge"):  # arc_val: ARC validation split (never trained on, never evaluated: eval uses test)
        cfgs = ("ARC-Easy",) if name == "arc_easy" else ("ARC-Challenge",) if name == "arc_challenge" else ("ARC-Easy", "ARC-Challenge")
        for cfg in cfgs:
            for ex in load_dataset("allenai/ai2_arc", cfg, split="validation" if name == "arc_val" else "train"):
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
    elif name == "mmlu_val":
        for sp in ("validation", "dev"):
            for ex in load_dataset("cais/mmlu", "all", split=sp):
                out.append((f"{ex['question'].strip()}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", ex["choices"])) + "Answer:",
                            [" A", " B", " C", " D"], int(ex["answer"])))
    elif name == "race":
        for ex in load_dataset("ehovy/race", "all", split="train"):
            out.append((f"{ex['article']}\nQuestion: {ex['question']}\nAnswer:", [" " + o for o in ex["options"]], "ABCD".index(ex["answer"])))
    elif name == "qasc":
        for ex in load_dataset("allenai/qasc", split="train"):
            if ex["answerKey"] not in ex["choices"]["label"]: continue
            out.append((f"Question: {ex['question']}\nAnswer:", [" " + t for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])))
    elif name == "csqa":
        for ex in load_dataset("tau/commonsense_qa", split="train"):
            if ex["answerKey"] not in ex["choices"]["label"]: continue
            out.append((f"Question: {ex['question']}\nAnswer:", [" " + t for t in ex["choices"]["text"]], ex["choices"]["label"].index(ex["answerKey"])))
    elif name == "siqa":
        for ex in load_dataset("allenai/social_i_qa", split="train"):
            out.append((f"{ex['context']}\nQuestion: {ex['question']}\nAnswer:", [" " + ex[k] for k in ("answerA", "answerB", "answerC")], int(ex["label"]) - 1))
    random.Random(0).shuffle(out)
    return out[:limit] if limit else out


def as_pairs(ex):
    """-> list of (context, continuation) for every option, gold."""
    c, conts, g = ex
    if isinstance(c, list): return [(ci, conts) for ci in c], g  # winogrande: contexts vary, continuation fixed
    return [(c, e) for e in conts], g


def mixture(names, seed=0, per_task_cap=None, holdout=0, held=None):
    """Round-robin over tasks so small tasks are not drowned (each task cycles independently).
    seed != 0 also reshuffles each task's example order (different data order per seed, e.g. for expert soups).
    holdout N: the last N examples of each task (TRAIN split) are removed from training and put in held[task]
    (early stopping without touching any evaluation split)."""
    data = {}
    for n in names:  # a dataset that fails to load (e.g. a script-based repo) is skipped, not fatal
        try:
            D = load(n, per_task_cap)
            if holdout and len(D) > 2 * holdout:
                if held is not None: held[n] = D[-holdout:]
                D = D[:-holdout]
            if seed: random.Random(seed).shuffle(D)
            data[n] = D; print("task", n, len(D), flush=True)
        except Exception as ex: print("SKIP task", n, repr(ex)[:200], flush=True)
    names = [n for n in names if data.get(n)]; rng = random.Random(seed); idx = {n: 0 for n in names}
    while True:
        n = rng.choice(names); D = data[n]; ex = D[idx[n] % len(D)]; idx[n] += 1
        yield n, ex
