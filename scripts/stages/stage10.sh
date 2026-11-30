#!/bin/bash
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s10_T12000 --T 12000 --H 600 --methods ens,heal_cross,heal_diag,dense_flop,grow1
echo QUEUE10_DONE
