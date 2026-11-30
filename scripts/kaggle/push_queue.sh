#!/bin/bash
# Push queued Kaggle kernels as CPU slots free up (limit 5 concurrent CPU sessions). Usage: push_queue.sh k1 k2 ...
cd "$(dirname "$0")/kernels"
for k in "$@"; do
  until out=$(timeout 120 kaggle kernels push -p "$k" 2>&1 | tail -1); ! echo "$out" | grep -q "Maximum batch CPU session"; do sleep 600; done  # gentle: Kaggle rate-limits (HTTP 429) frequent API calls
  echo "$(date -u +%H:%M) $k: $out"
done
