#!/bin/bash
# Test of the batch-size reading: the same MoE from scratch with an 8x (=K) larger batch and 8x fewer steps (same FLOPs).
# If it lands near BTX (1.816) rather than moe_flop (1.762), independent workers lose because they buy batch, not steps.
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--K 8 --d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G --shared_io"
python3 scripts/run_experiment.py --name loc_moe_K8 $C --methods moe_flop@1@b8,moe_flop@1@b2
echo BIGBATCH_DONE
