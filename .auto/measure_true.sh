#!/usr/bin/env bash
# E2D on tiny pretrained models (see .auto/prompt.md "Session 4"). Runs on Kaggle GPU, never on this machine.
# Prints exactly ONE line when the result exists: score=<ten-task mean %> std=<standard error> time_s=<seconds>
# Otherwise pushes (once) or polls the kernel, prints PENDING/ERROR to stderr and exits 3 / 4.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
# Optional E2D_RECIPE=<candidate .py>: measure that candidate in place of e2d/e2dtrue/recipe.py without touching the
# tracked file (same hash as copying it over recipe.py)
REC=${E2D_RECIPE:-e2d/e2dtrue/recipe.py}
python3 -c "import ast,glob,sys;[ast.parse(open(f).read()) for f in glob.glob('e2d/e2dtrue/*.py')+[sys.argv[1]]]" "$REC"
H=$(cat e2d/e2dtrue/__init__.py "$REC" e2d/e2dtrue/run.py e2d/hf_merge.py scripts/gpu/heal_hf.py | sha1sum | cut -c1-8)
SLUG=e2d12b-t-$H; RES=.auto/results/true_$H.json; mkdir -p .auto/results
# alias: a code change that cannot affect this recipe's result reuses the kernel already run (.alias_of_<hash> marker)
AL=$( (ls .auto/kernels/$SLUG/.alias_of_* 2>/dev/null || true) | head -1 | sed "s/.*\.alias_of_//"); [ -n "$AL" ] && SLUG=e2d12b-t-$AL
line() { python3 -c "import json;d=json.load(open('$1'));print(f\"score={d['score']:.4f} std={d['std']:.4f} time_s={d['time_s']:.0f}\")"; }
if [ -f "$RES" ]; then line "$RES"; exit 0; fi
kaggle config set -n proxy -v "$HTTPS_PROXY" >/dev/null 2>&1 || true
if [ ! -f ".auto/kernels/$SLUG/.pushed" ]; then
  python3 scripts/kaggle/make_e2d12b_kernel.py true --hash "$H" --recipe "$REC" ${E2D_CPU:+--cpu} >/dev/null  # E2D_CPU=1: CPU session
  OUT=$(cd ".auto/kernels/$SLUG" && timeout 60 kaggle kernels push -p . 2>&1 | grep -v Warning || true)
  if echo "$OUT" | grep -q "successfully pushed"; then touch ".auto/kernels/$SLUG/.pushed"; echo "PENDING pushed $SLUG" >&2
  else echo "PENDING not pushed ($SLUG): $OUT" >&2; fi
  exit 3
fi
python3 - "$SLUG" "$RES" <<'PY'
import json, os, re, sys, time
from kaggle.api.kaggle_api_extended import KaggleApi
from kaggle.rest import ApiException
slug, res = sys.argv[1:3]; api = KaggleApi(); api.authenticate()
u = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]
def call(fn, *a):
    for i in range(int(os.environ.get("E2D_TRIES", 4))):  # E2D_TRIES=1 while the log endpoint is throttled
        try: return fn(*a)
        except ApiException as e:
            if e.status != 429: raise
            time.sleep(int((e.headers or {}).get("Retry-After", 60)) + 15 * (i + 1))
    raise RuntimeError("rate limited")
st = call(api.kernels_status, f"{u}/{slug}"); st = st.get("status") if isinstance(st, dict) else st
if str(st) in ("error", "cancelAcknowledged"): sys.stderr.write(f"ERROR kernel {slug} status {st}\n"); sys.exit(4)
if str(st) != "complete": sys.stderr.write(f"PENDING {slug} status={st}\n"); sys.exit(3)
time.sleep(10)
L = "".join(x.get("data", "") for x in json.loads(api.process_response(call(api.kernel_output_with_http_info, u, slug))["log"]))
m = re.search(r"RESULT score=([\d.]+) std=([\d.]+) time_s=(\d+)", L)
if not m: sys.stderr.write("ERROR no RESULT line\n" + L[-1500:]); sys.exit(4)
out = {"score": float(m[1]), "std": float(m[2]), "time_s": float(m[3]), "slug": slug}
for l in L.splitlines():
    if l.startswith("RESJSON "): out["detail"] = json.loads(l[8:])
json.dump(out, open(res, "w"), indent=1)
PY
line "$RES"
