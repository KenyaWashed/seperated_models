#!/bin/bash
# Extend the d=32 crossover curve to K=32 (equal FLOPs; E2D hierarchical H1 = H K/2 = 4800, frozen IO)
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G"
python3 scripts/run_experiment.py --name loc_feh_K32 --K 32 $C --freeze_emb --freeze_head --methods ens,hier@4800-0,small_flop
echo K32_DONE
