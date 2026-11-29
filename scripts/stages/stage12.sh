#!/bin/bash
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s1_domain --T 1500 --H 600 --H1 600 --H2 300 --methods hierc
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --H1 600 --H2 300 --methods hierc
echo QUEUE12_DONE
