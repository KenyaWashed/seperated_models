#!/bin/bash
# Stage 29: is the ring's advantage DEGREE BALANCE? random 2-regular digraphs (each expert reads 2, is read by 2)
cd "$(dirname "$0")/../.."
until grep -q QUEUE28_DONE logs/queue.out; do sleep 30; done
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods topo_reg1,topo_reg2,topo_reg3,topo_reg4
echo QUEUE29_DONE
