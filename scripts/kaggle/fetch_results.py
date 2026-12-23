"""Save the result lines of finished Kaggle kernels, gently (the Kaggle API rate-limits the account: HTTP 429).
  python3 scripts/kaggle/fetch_results.py e2d12b-f-ho-qwen15=.auto/results/full_ho-qwen15.json:split \
      e2d12b-ref-m=.auto/results/ref_{name}.json:named e2d12b-audit=.auto/results/audit_full.json:audit
Modes: split  -> {"visible": {...}, "hidden": {...}} from "RESJSON <split> {json}" lines
       named  -> one file per "RESJSON <name> {json}" line ({name} in the path)
       gen    -> the "RESJSON visible {json}" object only
       audit  -> the "AUDIT {json}" object
Kernels that are not complete are skipped. Username from ~/.kaggle/kaggle.json (never committed)."""
import json, os, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
from kaggle.rest import ApiException

api = KaggleApi(); api.authenticate()
U = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]


def call(fn, *args):
    for i in range(12):
        try: return fn(*args)
        except ApiException as e:
            if e.status != 429: raise
            w = int((e.headers or {}).get("Retry-After", 60)) + 15 * (i + 1); print("429, waiting", w, flush=True); time.sleep(w)
    raise RuntimeError("rate limited")


for spec in sys.argv[1:]:
    slug, rest = spec.split("=", 1); path, mode = rest.rsplit(":", 1)
    st = call(api.kernels_status, f"{U}/{slug}"); st = st.get("status") if isinstance(st, dict) else st
    print(slug, st, flush=True); time.sleep(15)
    if str(st) != "complete": continue
    L = "".join(x.get("data", "") for x in json.loads(api.process_response(call(api.kernel_output_with_http_info, U, slug))["log"]))
    out = {}
    for l in L.splitlines():
        if mode == "audit" and l.startswith("AUDIT "): out = json.loads(l[6:])
        elif l.startswith("RESJSON "):
            _, key, js = l.split(" ", 2); out[key] = json.loads(js)
    if not out: print("  no result lines; log tail:", L[-600:]); continue
    if mode == "named":
        for k, v in out.items(): json.dump(v, open(path.format(name=k), "w"), indent=1); print("  saved", path.format(name=k))
    else:
        json.dump(out.get("visible", out) if mode == "gen" else out, open(path, "w"), indent=1); print("  saved", path)
    time.sleep(20)
