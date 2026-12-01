#!/bin/bash
# Push queued Kaggle kernels as CPU slots free up (limit 5 concurrent CPU sessions). Usage: push_queue.sh k1 k2 ...
# Retries until Kaggle confirms the push; re-points the CLI at the current proxy each time (its port changes on restarts).
cd "$(dirname "$0")/kernels"
for k in "$@"; do
  until kaggle config set -n proxy -v "$HTTPS_PROXY" >/dev/null 2>&1; out=$(timeout 120 kaggle kernels push -p "$k" 2>&1 | tail -1); echo "$out" | grep -q "successfully pushed"; do sleep 600; done  # gentle: avoid HTTP 429
  echo "$(date -u +%H:%M) $k: $out"
done
