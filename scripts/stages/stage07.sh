#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q QUEUE6_DONE logs/stage6.out; do sleep 30; done
python3 scripts/run_experiment.py --name s1_domain --T 1500 --H 600 --methods grow1
echo QUEUE7_DONE
