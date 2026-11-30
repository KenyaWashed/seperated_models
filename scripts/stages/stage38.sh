#!/bin/bash
# Stage 38: PRE-REGISTERED test of the local additive degree law (analysis/local_law.py, fit a=0.670, alpha=0.77 on
# s4_K8). Same 24 edges as the hypercube (measured 2.102), unbalanced degrees. Predicted bpb (written before running):
#   bistar 2.113 | outheavy 2.115 | inheavy 2.135   (hypercube predicted 2.085)
# Plus recurrence x topology: if multi-hop matters, ring@loop2 -> circ2-like (2.072); the LOCAL law predicts ~ring (2.144).
cd "$(dirname "$0")/../.."
until grep -q QUEUE35_DONE logs/stage35.out 2>/dev/null; do sleep 60; done
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods topo_bistar,topo_inheavy,topo_outheavy,topo_ring@loop2,topo_cycle@loop2
echo QUEUE38_DONE
