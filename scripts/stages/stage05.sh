#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q QUEUE4_DONE logs/stage4.out; do sleep 30; done
python3 scripts/run_experiment.py --name s1_domain --T 1500 --H 600 --methods heal_dlr8,heal_dlr32
python3 scripts/run_experiment.py --name s3_long --T 1500 --H 2400 --methods heal_dlr32
echo QUEUE5_DONE
