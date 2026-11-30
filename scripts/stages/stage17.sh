#!/bin/bash
# Stage 17: fair dense baselines at width 512 (lr 3e-3 diverged) + heal_full at scale
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s16_d128 --K 4 --d 128 --h 2 --T 3000 --H 600 --methods dense_flop@lr1e-3,dense_flop@lr5e-4,heal_full
echo QUEUE17_DONE
