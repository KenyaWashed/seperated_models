#!/bin/bash
# Stage 33: ROLE vs WIDTH. Equal-width experts, expert 0 a generalist (all data), the others domain specialists.
# Does the star (hub = generalist) win because of the hub's role (Stage 31 had role AND width asymmetry)?
cd "$(dirname "$0")/../.."
until grep -q QUEUE32_DONE logs/stage32.out 2>/dev/null; do sleep 30; done
python3 scripts/run_experiment.py --name s33_role_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --generalist 1 \
  --methods ens,topo_none,topo_star,topo_hubin,topo_hubout,topo_ring,topo_starring,topo_all
python3 scripts/run_experiment.py --name s33_role_K4 --K 4 --d 64 --h 2 --T 1500 --H 600 --generalist 1 \
  --methods ens,topo_none,topo_star,topo_hubin,topo_hubout,topo_ring,topo_all
echo QUEUE33_DONE
