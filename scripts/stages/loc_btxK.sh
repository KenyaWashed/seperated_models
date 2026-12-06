#!/bin/bash
# Does BTX scale with K like E2D? d=32, T=800, shared frozen emb (same init), fine-tune at EQUAL FLOPs to the single small
# model / E2D: a width-Kd step costs (K)^2 small steps, so H=300 flat steps = 300 K^2 small steps -> btx@x(K^2)
# refs (d=32): single small K=8 2.102, K=16 2.043; E2D frozen IO hier K=8 2.198, K=16 1.968
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G --shared_io"
python3 scripts/run_experiment.py --name loc_sio_K8 --K 8 $C --methods ens,btx@x8,btx@x64
python3 scripts/run_experiment.py --name loc_sio_K16 --K 16 $C --methods ens,btx@x256
echo BTXK_DONE
