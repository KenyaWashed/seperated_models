#!/bin/bash
# Stage 15: number of pieces at fixed merged width 256 (K=2,d=128). Stage 16: scale-up (K=4,d=128 -> width 512).
cd "$(dirname "$0")/../.."
until grep -q QUEUE14_DONE logs/stage14.out; do sleep 30; done
python3 scripts/run_experiment.py --name s15_K2 --K 2 --d 128 --h 4 --T 1500 --H 600 --methods ens,heal_cross,heal_diag,dense_flop
python3 scripts/run_experiment.py --name s16_d128 --K 4 --d 128 --h 2 --T 3000 --H 600 --methods ens,heal_cross,heal_diag,dense_flop
echo QUEUE15_DONE
