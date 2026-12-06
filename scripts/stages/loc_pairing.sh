#!/bin/bash
# WHO should be paired in the hierarchical merge? neighbouring domains (hier, default) vs far (hierf) vs random (hierp1)
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G --freeze_emb --freeze_head"
python3 scripts/run_experiment.py --name loc_feh_K8 --K 8 $C --methods hierf@1200-0,hierp1@1200-0
python3 scripts/run_experiment.py --name loc_feh_K16 --K 16 $C --methods hierf@2400-0,hierp1@2400-0
echo PAIR_DONE
