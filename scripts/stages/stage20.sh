#!/bin/bash
# Stage 20: crossover at width 512, larger budget T=12000
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s20_d128_T12k --K 4 --d 128 --h 2 --T 12000 --H 600 --methods ens,heal_cross,heal_diag,dense_flop@lr5e-4,grow1
echo QUEUE20_DONE
