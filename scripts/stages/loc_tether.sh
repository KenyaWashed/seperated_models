#!/bin/bash
# TETHERED experts: non-MLP weights pulled towards the shared init during phase A (no communication), T=1600 where
# plain BTX degrades (sio BTX 2.280 / 2.253 vs E2D frozen IO 2.234 / 2.238). Shared frozen emb + head.
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'
for t in 0 0.001 0.01; do
python3 scripts/run_experiment.py --name loc_teth${t}_T16 --K 4 --d 32 --L 4 --h 1 --T 1600 --H 300 --data_glob "$G" --shared_io --freeze_head --tether $t --methods ens,btx@x8,hier@600-0
done
echo TETHER_DONE
