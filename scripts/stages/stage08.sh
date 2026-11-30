#!/bin/bash
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s8_branch --seed_steps 1500 --shard random --T 1500 --H 600 --methods ens,heal_cross,heal_full,heal_diag
python3 scripts/run_experiment.py --name s8_grow1_T6000 --T 6000 --H 600 --methods grow1
echo QUEUE8_DONE
