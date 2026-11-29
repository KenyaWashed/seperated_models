#!/bin/bash
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s3_long --T 1500 --H 2400 --methods heal_cross,heal_full,dense_flop
python3 scripts/run_experiment.py --name s3_iid --shard random --T 1500 --H 600 --methods ens,heal_cross,heal_diag,heal_full
python3 scripts/run_experiment.py --name s3_seed1 --seed 1 --T 1500 --H 600 --methods ens,heal_cross,heal_diag,dense_flop
echo QUEUE_DONE
