#!/bin/bash
# Stage 39: BUS connectors (e2d/bus.py) vs pairwise topologies, same K=8 experts as s4_K8 (re-trained deterministically).
# bus@8 has ~1/4 of the ring's connector params, bus@32 ~= ring. Question: can a linear-cost shared channel reach
# all-to-all quality (local law: every expert reads all K-1 others) and does rank or degree limit it?
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s39_bus_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods bus@8,bus@32,topo_ring,topo_none,topo_all,bus@2
echo QUEUE39_DONE
