#!/bin/bash
# Stage 24: CONNECTION TOPOLOGY of independently trained experts (user idea: the arrangement matters).
# Experts frozen; only connector blocks allowed by the topology (+ norms, head) are healed, H=600.
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 \
  --methods topo_none,topo_chain,topo_star,topo_ring,topo_rand,topo_hypercube,topo_all,topo_all@L0-2,topo_all@L2-4
python3 scripts/run_experiment.py --name s4_T6000 --K 4 --d 64 --h 2 --T 6000 --H 600 \
  --methods topo_none,topo_chain,topo_star,topo_ring,topo_all,topo_all@L0-2,topo_all@L2-4
echo QUEUE24_DONE
