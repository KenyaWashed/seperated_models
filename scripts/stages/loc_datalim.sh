#!/bin/bash
# Data-limited test at d=32 K=8: 1/8 corpus (~80 epochs for the joint run). Does composition now beat joint MoE?
cd "$(dirname "$0")/../.."
until grep -q BRANCH_DONE logs/loc_branch.out; do sleep 30; done
C="--K 8 --d 32 --L 4 --h 1 --T 800 --H 300 --shared_io --data_dir data_s8"
python3 scripts/run_experiment.py --name loc_dl8_K8 $C --methods ens,moe_flop,small_flop,btx@x64
echo DATALIM_DONE
