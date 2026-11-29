#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q QUEUE5_DONE logs/stage5.out; do sleep 30; done
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --methods dense_flop,heal_diag
python3 scripts/run_experiment.py --name s6_T6000_long --T 6000 --H 2400 --methods heal_full,dense_flop
echo QUEUE6_DONE
