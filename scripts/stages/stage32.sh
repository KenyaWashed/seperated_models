#!/bin/bash
# Stage 32: degree-balanced LEARNED topology. Reuse the group-lasso block scores of topo_learn and pick
#   R: every expert reads its 2 best others (in-degree regular)   B: in = out = 2, max total score
#   A: in = out = 2, MIN total score (control: does the learned score matter once the graph is balanced?)
cd "$(dirname "$0")/../.."
until grep -q QUEUE31_DONE logs/stage31.out 2>/dev/null; do sleep 30; done
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods topo_learnR@1e-3,topo_learnB@1e-3,topo_learnA@1e-3
python3 scripts/run_experiment.py --name s4_T6000 --K 4 --d 64 --h 2 --T 6000 --H 600 --methods topo_learnR@1e-3,topo_learnB@1e-3,topo_learnA@1e-3
echo QUEUE32_DONE
