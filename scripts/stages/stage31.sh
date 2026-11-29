#!/bin/bash
# Stage 31: heterogeneous hub+spokes arrangement vs uniform experts (equal phase-A compute, same merged width 256)
cd "$(dirname "$0")/../.."
until grep -q QUEUE30_DONE logs/stage30.out 2>/dev/null; do sleep 30; done
python3 scripts/hetero.py
python3 scripts/run_experiment.py --name s1_domain --K 4 --d 64 --h 2 --T 1500 --H 600 --methods topo_none,topo_star,topo_all
echo QUEUE31_DONE
