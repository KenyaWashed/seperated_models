#!/bin/bash
# Stage 26: robustness of the topology findings + combining them
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods topo_rand1,topo_rand2,topo_ring@L0-2,topo_ring@L2-4
python3 scripts/run_experiment.py --name s3_seed1 --K 4 --d 64 --h 2 --T 1500 --H 600 --seed 1 \
  --methods topo_none,topo_chain,topo_ring,topo_all,topo_all@L0-2,topo_all@L2-4,topo_learn@1e-3,route,stack
python3 scripts/run_experiment.py --name s4_T6000 --K 4 --d 64 --h 2 --T 6000 --H 600 --methods topo_ring@L2-4,topo_ring@L0-2
echo QUEUE26_DONE
