#!/bin/bash
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s9_T3000 --T 3000 --H 600 --methods ens,heal_cross,heal_full,heal_diag,grow1,dense_flop
echo QUEUE9_DONE
