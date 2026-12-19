#!/usr/bin/env bash
# E2D-1.2B fixed light benchmark (see .auto/benchmark.md). Runs on Kaggle CPU, never on this machine.
#   .auto/measure.sh            measure the current e2d/e2d12b/ code (the candidate)
#   .auto/measure.sh base       baseline 1: LFM2-1.2B as released
# Prints exactly ONE line when the result exists:  score=<mean> std=<seed std> time_s=<seconds>
# Otherwise pushes (once) or polls the Kaggle kernel, prints PENDING/ERROR to stderr and exits 3 / 4.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
python3 -c "import ast,glob;[ast.parse(open(f).read()) for f in glob.glob('e2d/e2d12b/*.py')]"   # fast syntax pre-check
KIND=${1:-pipeline}
SRC=${SRC:-e2d12b-x}   # branch kernel; the frozen benchmark uses e2d12b-x, idea rounds that retrain branches set SRC
if [ "$KIND" = base ]; then H=base; else H=$(cat e2d/e2d12b/*.py | sha1sum | cut -c1-8); [ "$SRC" != e2d12b-x ] && H=$H-$(echo "$SRC" | sed "s/,e2d12b-/-/g"); fi   # several sources: e2d12b-xfull,e2d12b-xfull-k -> e2d12b-xfull-xfull-k
SLUG=e2d12b-m-$H; RES=.auto/results/$H.json; mkdir -p .auto/results
line() { python3 -c "import json;d=json.load(open('$1'));print(f\"score={d['score']:.4f} std={d['std']:.4f} time_s={d['time_s']:.0f}\")"; }
if [ -f "$RES" ]; then line "$RES"; exit 0; fi
kaggle config set -n proxy -v "$HTTPS_PROXY" >/dev/null 2>&1 || true
if [ ! -f ".auto/kernels/$SLUG/.pushed" ]; then
  python3 scripts/kaggle/make_e2d12b_kernel.py measure --hash "$H" --kind "$KIND" --src "$SRC" >/dev/null
  OUT=$(cd ".auto/kernels/$SLUG" && timeout 60 kaggle kernels push -p . 2>&1 | grep -v Warning || true)
  if echo "$OUT" | grep -q "successfully pushed"; then touch ".auto/kernels/$SLUG/.pushed"; echo "PENDING pushed $SLUG" >&2
  else echo "PENDING not pushed ($SLUG): $OUT" >&2; fi
  exit 3
fi
U=$(python3 -c "import json,os;print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])")
ST=$(timeout 60 kaggle kernels status "$U/$SLUG" 2>&1 | grep -o '"[a-zA-Z]*"$' | tr -d '"' || true)
case "$ST" in
  complete)
    python3 - "$SLUG" "$RES" <<'PY'
import json, os, re, sys
from kaggle.api.kaggle_api_extended import KaggleApi
slug, res = sys.argv[1:3]; api = KaggleApi(); api.authenticate()
u = json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"]
L = "".join(x.get("data", "") for x in json.loads(api.process_response(api.kernel_output_with_http_info(u, slug))["log"]))
m = re.search(r"RESULT score=([\d.]+) std=([\d.]+) time_s=(\d+)", L)
if not m: sys.stderr.write("ERROR no RESULT line in the kernel log\n" + L[-1500:]); sys.exit(4)
json.dump({"score": float(m[1]), "std": float(m[2]), "time_s": float(m[3]), "slug": slug}, open(res, "w"))
PY
    line "$RES";;
  error|cancelAcknowledged) echo "ERROR kernel $SLUG status $ST" >&2; exit 4;;
  *) echo "PENDING $SLUG status=${ST:-unknown}" >&2; exit 3;;
esac
