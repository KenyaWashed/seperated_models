#!/bin/bash
# Does the E2D-vs-single-small-model margin grow with K at d=32 too? (Kaggle d=64: K=4 -0.06, K=8 0.00, K=16 +0.12)
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G"
python3 scripts/run_experiment.py --name loc_feh_K8 --K 8 $C --freeze_emb --freeze_head --methods small_flop,hier@1200-0
python3 scripts/run_experiment.py --name loc_feh_K16 --K 16 $C --freeze_emb --freeze_head --methods ens,hier@2400-0
python3 scripts/run_experiment.py --name loc_ind_K16 --K 16 $C --methods ens,hier@2400-0,small_flop
echo KSCALE_DONE
