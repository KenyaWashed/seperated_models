#!/bin/bash
# Stage 27: topology matched to data (ring over domain-adjacent experts vs ring over permuted experts)
#           + per-layer learned topology (same total edge budget)
# Stage 28: topology at scale (width-512 experts, s16_d128)
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods topo_ringperm1,topo_ringperm2,topo_ringperm3,topo_learnL@1e-3
python3 scripts/run_experiment.py --name s4_T6000 --K 4 --d 64 --h 2 --T 6000 --H 600 --methods topo_ringperm1,topo_ringperm2,topo_learnL@1e-3
echo QUEUE27_DONE
python3 scripts/run_experiment.py --name s16_d128 --K 4 --d 128 --h 2 --T 3000 --H 600 --methods topo_none,topo_ring,topo_all@L2-4,topo_learn@1e-3
echo QUEUE28_DONE
