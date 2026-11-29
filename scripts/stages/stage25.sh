#!/bin/bash
# Stage 25: learned topology (group lasso -> top-m edges -> re-heal) + non-width arrangements (routing, serial stack)
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods topo_learn@1e-3,route,stack
python3 scripts/run_experiment.py --name s4_T6000 --K 4 --d 64 --h 2 --T 6000 --H 600 --methods topo_learn@1e-3,route,stack
echo QUEUE25_DONE
