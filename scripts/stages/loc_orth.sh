#!/bin/bash
# jointly orthogonal frozen interfaces vs independent random frozen interfaces (loc_feh_*)
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'
for s in 0 1; do
python3 scripts/run_experiment.py --name loc_orth_s$s --K 4 --d 32 --L 4 --h 1 --T 800 --H 300 --seed $s --data_glob "$G" --orth_io --freeze_head --methods ens,heal_cross,hier@600-0
done
python3 scripts/run_experiment.py --name loc_orth_K8 --K 8 --d 32 --L 4 --h 1 --T 800 --H 300 --data_glob "$G" --orth_io --freeze_head --methods ens,heal_cross,hier@600-0
echo ORTH_DONE
