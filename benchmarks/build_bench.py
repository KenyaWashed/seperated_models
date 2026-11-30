"""Download standard LM benchmarks (official splits) as byte-level corpora for run_experiment.py.
PTB (Mikolov et al.; Zaremba et al. mirror) and WikiText-2 (Merity et al.; PyTorch-examples mirror),
plus BLiMP (Warstadt et al., 2020) for zero-shot evaluation."""
import os, json, sys, urllib.request
import numpy as np
SRC = {
 "ptb": {s: f"https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.{s}.txt" for s in ("train", "valid", "test")},
 "wt2": {s: f"https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/{s}.txt" for s in ("train", "valid", "test")},
}
BLIMP = "https://raw.githubusercontent.com/alexwarstadt/blimp/master/data/"
PARADIGMS = "https://raw.githubusercontent.com/alexwarstadt/blimp/master/README.md"

def get(u): return urllib.request.urlopen(u, timeout=60).read()

def build(name, out):
    os.makedirs(out, exist_ok=True)
    raw = {s: get(u) for s, u in SRC[name].items()}
    for s, b in raw.items(): open(f"{out}/{s}.txt", "wb").write(b)
    tr = np.frombuffer(raw["train"], np.uint8)
    tr.tofile(f"{out}/train.bin"); np.frombuffer(raw["valid"], np.uint8).tofile(f"{out}/val.bin")
    np.frombuffer(raw["test"], np.uint8).tofile(f"{out}/test.bin")
    n = 64; offs = [len(tr) * i // n for i in range(n + 1)]  # 64 contiguous chunks (for iid/domain modes)
    json.dump({"offsets": offs, "domains": [str(i) for i in range(n)]}, open(f"{out}/meta.json", "w"))
    print(name, {s: len(b) for s, b in raw.items()}, "words(test)", len(raw["test"].split()))

if __name__ == "__main__":
    for nm in sys.argv[1:] or ["ptb", "wt2"]:
        if nm == "blimp":
            os.makedirs("data_blimp", exist_ok=True)
            # paradigm list: 67 jsonl files
            names = json.load(open(os.path.join(os.path.dirname(__file__), "blimp_paradigms.json")))
            for p in names:
                f = f"data_blimp/{p}.jsonl"
                if not os.path.exists(f): open(f, "wb").write(get(BLIMP + p + ".jsonl"))
            print("blimp", len(names))
        else: build(nm, f"data_{nm}")
