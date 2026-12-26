"""Three byte-level domains built from files already on this machine: python, cpp (C++ headers), prose (docs text).
Split by file hash: 90% train, 5% dev (used to pick merge scale), 5% test (reported)."""
import os, glob, hashlib, subprocess, numpy as np
OUT = os.environ.get("DATA", "/home/user/heal/data"); DOM = ["python", "cpp", "prose"]
def files():
    f = {"python": sorted(glob.glob("/usr/lib/python3.1[123]/**/*.py", recursive=True))}
    inc = subprocess.run("find / -xdev \\( -name '*.h' -o -name '*.hpp' \\) -path '*torch/include*' 2>/dev/null", shell=True, capture_output=True, text=True).stdout.split("\n")
    f["cpp"] = sorted(x for x in inc if x)
    doc = subprocess.run("find / -xdev \\( -name '*.rst' -o -name '*.txt' -o -name '*.md' -o -name METADATA -o -name '*.pod' \\) -size +2k -not -path '/proc/*' -not -path '/mnt/*' -not -path '/root/*' -not -path '/home/*' -not -path '/tmp/*' 2>/dev/null", shell=True, capture_output=True, text=True).stdout.split("\n")
    f["prose"] = sorted(x for x in doc if x and "license" not in x.lower() and "copying" not in x.lower() and "sources.txt" not in x.lower() and "entry_points" not in x)
    return f
def build():
    os.makedirs(OUT, exist_ok=True)
    for d, fs in files().items():
        sp, seen = {"train": [], "dev": [], "test": []}, set()
        for p in fs:
            try: b = open(p, "rb").read()[:200_000]
            except Exception: continue
            h = hashlib.md5(b).hexdigest()
            if h in seen or b"\0" in b: continue
            seen.add(h); r = int(h, 16) % 20; sp["test" if r == 0 else "dev" if r == 1 else "train"].append(b)
        for s, bs in sp.items(): np.frombuffer(b"".join(bs), dtype=np.uint8).tofile(f"{OUT}/{d}.{s}.bin")
        print(d, {s: (len(b), round(sum(map(len, b)) / 1e6, 2)) for s, b in sp.items()})
if __name__ == "__main__": build()
