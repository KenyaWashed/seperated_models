#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q QUEUE_DONE results_s3.out; do sleep 30; done
python3 exp/run.py --name s4_T6000 --T 6000 --H 600 --methods ens,heal_cross,heal_full
python3 exp/run.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods ens,heal_cross,heal_diag,dense_flop
echo QUEUE4_DONE
