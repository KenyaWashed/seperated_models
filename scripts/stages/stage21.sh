#!/bin/bash
# Stage 21: longer healing (H=2400) at width 512, T=12k (reuses Stage-20 experts and single model)
# Stage 22: T=6k midpoint of the width-512 crossover
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s21_d128_T12k_H2400 --K 4 --d 128 --h 2 --T 12000 --H 2400 --methods heal_cross,dense_flop@lr5e-4,grow1
python3 scripts/run_experiment.py --name s22_d128_T6k --K 4 --d 128 --h 2 --T 6000 --H 600 --methods ens,heal_cross,dense_flop@lr5e-4,grow1
echo QUEUE21_DONE
