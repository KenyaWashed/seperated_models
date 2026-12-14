#!/bin/bash
# CPU pilot: K=4 d=32 E2D, shared frozen emb, hier healing. Metric = mean val bpb over seeds 0,1 (lower better).
cd "$(dirname "$0")/.."
EXTRA="${E2D_EXTRA:-}"
S=$(date +%s); tot=0
for s in 0 1; do
  n=ar_$$_$s; rm -rf results/$n
  python3 scripts/run_experiment.py --name $n --K 4 --d 32 --L 4 --h 1 --T 800 --H 300 --seed $s --shared_io --methods hier@600-0 $EXTRA > /tmp/$n.out 2>&1
  v=$(grep -E '^hier@600-0:' /tmp/$n.out | awk '{print $2}')
  [ -z "$v" ] && { tail -5 /tmp/$n.out; exit 1; }
  echo "seed $s val_bpb $v"; tot=$(python3 -c "print($tot+$v)")
done
echo "METRIC val_bpb=$(python3 -c "print(round($tot/2,4))")"
echo "METRIC secs=$(( $(date +%s)-S ))"
