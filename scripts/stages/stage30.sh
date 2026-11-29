#!/bin/bash
# Stage 30: degree curve over REGULAR wirings (balance fixed): cycle d=1, ring d=2, hypercube d=3, circ2 d=4, circ3 d=6, all d=7
cd "$(dirname "$0")/../.."
until grep -q QUEUE29_DONE logs/stage29.out; do sleep 30; done
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods topo_cycle,topo_circ2,topo_circ3
echo QUEUE30_DONE
