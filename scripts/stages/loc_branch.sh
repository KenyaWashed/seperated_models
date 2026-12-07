#!/bin/bash
# LATE BRANCHING (batch-size reading): joint MoE for a fraction f of the budget, then K=8 independent copies on domain
# shards (equal FLOPs, no communication), weight-averaged. Refs: joint all the way 1.762; 8x batch 1.846; BTX 1.816.
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--K 8 --d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G --shared_io"
for M in moebranch@0.5 moebranch@0.5@seq moebranch@0.25 moebranch@0.75; do
  python3 scripts/run_experiment.py --name loc_moe_K8 $C --methods $M; done
echo BRANCH_DONE
