"""Fetch a finished Kaggle kernel's log and save it to results/kaggle/<slug>.json (RESJSON lines parsed).
Usage: python scripts/kaggle/klog.py <slug> [--user U]   (the log is empty while the kernel is still running)"""
import argparse, json, os
from kaggle.api.kaggle_api_extended import KaggleApi
p = argparse.ArgumentParser(); p.add_argument("slug"); p.add_argument("--user", default=None)
a = p.parse_args()
if not a.user: a.user = os.environ.get("KAGGLE_USERNAME") or json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]
api = KaggleApi(); api.authenticate()
r = api.process_response(api.kernel_output_with_http_info(a.user, a.slug)); L = r.get("log", "") or ""
try: L = "".join(x.get("data", "") for x in json.loads(L))
except Exception: pass
res = {}
for l in L.splitlines():
    if l.startswith("RESJSON"):
        _, name, js = l.split(" ", 2); res[name] = json.loads(js)
print("log chars", len(L), "| results", list(res))
for k, v in res.items(): print(k, {m: round(100 * x, 1) for m, x in v.items() if isinstance(x, float)})
if L:
    os.makedirs("results/kaggle", exist_ok=True)
    json.dump({"slug": a.slug, "results": res, "tail": L[-3000:]}, open(f"results/kaggle/{a.slug}.json", "w"), indent=1)
