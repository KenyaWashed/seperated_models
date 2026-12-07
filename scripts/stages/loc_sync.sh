#!/bin/bash
# How much COMMUNICATION during phase A closes the gap between independent experts (BTX 1.816) and joint training of the
# same MoE (1.762)? Experts average their shared non-FFN weights R times during phase A (FFNs private), then BTX x64.
# d=32, T=800, K=8, shared frozen emb (same init). R=0 is loc_sio_K8.
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--K 8 --d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G --shared_io"
for R in 4 16 64; do python3 scripts/run_experiment.py --name loc_sync${R}_K8 $C --sync $R --methods ens,btx@x64; done
echo SYNC_DONE
