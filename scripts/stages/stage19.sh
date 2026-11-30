#!/bin/bash
# Stage 19: crossover at width 512 -- grow-from-one (single d=128 trained 4*3000 steps) vs E2D
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s16_d128 --K 4 --d 128 --h 2 --T 3000 --H 600 --methods grow1
echo QUEUE19_DONE
