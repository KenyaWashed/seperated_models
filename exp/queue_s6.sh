#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q QUEUE5_DONE results_s5.out; do sleep 30; done
python3 exp/run.py --name s4_T6000 --T 6000 --H 600 --methods dense_flop,heal_diag
python3 exp/run.py --name s6_T6000_long --T 6000 --H 2400 --methods heal_full,dense_flop
echo QUEUE6_DONE
