#!/bin/bash
# CONTROL for BTX: same top-2 MoE trained from scratch on all data for the whole budget (phase A + healing). If it matches
# BTX, the BTX "win" is the MoE architecture (capacity), not the composition of independently trained experts.
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G --shared_io"
OMP_NUM_THREADS=2 python3 scripts/run_experiment.py --name loc_moe_K8 --K 8 $C --methods moe_flop
echo MOEFLOP_DONE
