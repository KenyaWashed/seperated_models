"""Data-limited control: keep every n-th TRAIN file of data/ (domains preserved), same val set."""
import json, os, shutil, sys, numpy as np
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(dst, exist_ok=True)
m = json.load(open(f"{src}/meta.json")); tr = np.fromfile(f"{src}/train.bin", dtype=np.uint8); o = m["offsets"]
keep = [i for i in range(len(m["domains"])) if i % n == 0]
parts = [tr[o[i]:o[i + 1]] for i in keep]; new = np.concatenate(parts); offs = np.cumsum([0] + [len(p) for p in parts])
new.tofile(f"{dst}/train.bin"); shutil.copy(f"{src}/val.bin", f"{dst}/val.bin")
json.dump({"offsets": offs.tolist(), "domains": [m["domains"][i] for i in keep]}, open(f"{dst}/meta.json", "w"))
print(f"{dst}: train {len(new)/1e6:.2f}MB of {len(tr)/1e6:.2f}MB, {len(keep)} files, {len(set(m['domains'][i] for i in keep))} domains")
