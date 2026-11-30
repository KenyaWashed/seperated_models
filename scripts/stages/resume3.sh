#!/bin/bash
# STRICTLY ONE experiment at a time (two restarts on Mon 08:32/08:44 while two experiments ran side by side).
# Order = scientific priority. Finished methods/configs are skipped, so re-running is safe.
cd "$(dirname "$0")/../.."
X="python3 scripts/run_experiment.py --K 8 --d 32 --h 1 --T 1500 --H 600"
$X --name s39_bus_K8 --methods bus@8,abus@8,bus@32,topo_ring,topo_none,topo_all,bus@2 >> logs/stage39.out 2>&1; echo QUEUE39_DONE >> logs/stage39.out
$X --name s4_K8 --methods topo_bistar,topo_inheavy,topo_outheavy,topo_ring@loop2,topo_cycle@loop2 >> logs/stage38.out 2>&1; echo QUEUE38_DONE >> logs/stage38.out
# Stage 40: PRE-REGISTERED K-scaling test of Proposition 2 (gap at fixed degree independent of K).
# K=16 experts of the same size (d=32, merged width 512). Predicted normalised gaps: cycle 0.512, ring 0.262, circ2 0.069
# (K=8 measured: 0.484, 0.267, 0.096). The alternative (gap set by the FRACTION of experts read) predicts much larger gaps.
python3 scripts/run_experiment.py --name s40_K16 --K 16 --d 32 --h 1 --T 1500 --H 600 --methods topo_none,topo_cycle,topo_ring,topo_circ2,topo_all >> logs/stage40.out 2>&1; echo QUEUE40_DONE >> logs/stage40.out
python3 scripts/run_experiment.py --name s33_role_K4 --K 4 --d 64 --h 2 --T 1500 --H 600 --generalist 1 \
  --methods ens,topo_none,topo_star,topo_hubin,topo_hubout,topo_ring,topo_all >> logs/stage33.out 2>&1; echo QUEUE33_DONE >> logs/stage33.out
python3 scripts/run_experiment.py --name s1_domain --K 4 --d 64 --h 2 --T 1500 --H 600 --methods heal_cross@loop2,heal_cross@loop3 >> logs/stage35.out 2>&1
$X --name s4_K8 --methods heal_cross,heal_cross@loop2 >> logs/stage35.out 2>&1; echo QUEUE35_DONE >> logs/stage35.out
for c in K2:none:h16 K4:cycle:rand:h16 w:0.514 w:0.5; do
  python3 scripts/decompose/heal_d2t.py --model HuggingFaceTB/SmolLM2-135M --config $c --steps 300 --eval_tokens 16384 --threads 4 >> logs/stage34.out 2>&1
done
echo RESUME3_DONE
