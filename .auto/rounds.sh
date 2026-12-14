#!/bin/bash
cd "$(dirname "$0")/.."
i=0
while IFS='|' read -r name extra; do
  i=$((i+1)); echo "== R$i $name: $extra"; E2D_EXTRA="$extra" .auto/measure.sh 2>&1 | grep -E 'METRIC|seed|rror'
done <<'L'
lr6e-3|--lr 0.006
hlr2e-3|--hlr 0.002
bs64|--bs 64
heads2|--h 2
L6|--L 6
seq256|--seq 256
H1_400|--H1 400
lr1.5e-3|--lr 0.0015
L
