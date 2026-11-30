"""Healing data drawn from the TRAINING splits of the evaluation suite, written in exactly the prompt formats that
scripts/gpu/evaluate.py scores (prompt + gold answer). Evaluation uses the test/validation splits only, so nothing
evaluated is trained on. ARC-Easy/Challenge train, BoolQ train, WinoGrande-XL train, HellaSwag train, MMLU auxiliary_train."""
import random
import re


def texts(seed=0):
    from datasets import load_dataset
    out = []
    for sub in ("ARC-Easy", "ARC-Challenge"):
        for ex in load_dataset("allenai/ai2_arc", sub, split="train"):
            if ex["answerKey"] in ex["choices"]["label"]:
                out.append(f"Question: {ex['question']}\nAnswer: " + ex["choices"]["text"][ex["choices"]["label"].index(ex["answerKey"])])
    for ex in load_dataset("google/boolq", split="train"):
        out.append(f"{ex['passage']}\nQuestion: {ex['question']}?\nAnswer: " + ("yes" if ex["answer"] else "no"))
    for ex in load_dataset("allenai/winogrande", "winogrande_xl", split="train"):
        out.append(ex["sentence"].replace("_", ex["option1"] if ex["answer"] == "1" else ex["option2"]))
    pre = lambda s: re.sub(r"\[.*?\]", "", s.strip().replace(" [title]", ". ")).replace("  ", " ")
    for ex in load_dataset("Rowan/hellaswag", split="train"):
        out.append(pre(ex["activity_label"] + ": " + ex["ctx_a"] + " " + ex["ctx_b"].capitalize()) + " " + pre(ex["endings"][int(ex["label"])]))
    for ex in load_dataset("cais/mmlu", "auxiliary_train", split="train"):
        ex = ex.get("train", ex)
        out.append(f"{ex['question'].strip()}\n" + "".join(f"{l}. {c}\n" for l, c in zip("ABCD", ex["choices"])) + "Answer: " + "ABCD"[ex["answer"]])
    random.Random(seed).shuffle(out)
    return out


def stream(seed=0):
    pool, ep = texts(seed), 0
    while True:
        for t in pool: yield t
        ep += 1; random.Random(seed + ep).shuffle(pool)
