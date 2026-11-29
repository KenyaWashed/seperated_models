#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q QUEUE10_DONE logs/stage10.out; do sleep 30; done
python3 scripts/run_experiment.py --name s1_domain --T 1500 --H 600 --H1 600 --H2 300 --methods hier
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --H1 600 --H2 300 --methods hier
echo QUEUE11_DONE
