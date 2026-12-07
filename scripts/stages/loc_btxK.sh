#!/bin/bash
# Does BTX scale with K like E2D, and does it beat the SAME MoE trained from scratch? d=32, T=800, shared frozen emb (same
# init). Equal FLOPs: a width-Kd step costs K^2 small steps, so H=300 flat steps = 300 K^2 small steps -> btx@x(K^2).
# moe_flop: same top-2 MoE from scratch for phase A + healing steps (slightly MORE FLOPs than BTX: phase A is dense-small).
# refs (d=32): single small K=8 2.102, K=16 2.043; E2D frozen IO hier K=8 2.198, K=16 1.968. Run SEQUENTIALLY (4 cores).
# K=16 at ~1/4 of the equal-FLOP budget for both (container restarts kill multi-hour runs): btx@x64 = 19200 steps,
# moe_flop@0.25 = 22400 steps (phase A included, so slightly more FLOPs than BTX's fine-tune).
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'; C="--d 32 --L 4 --h 1 --T 800 --H 300 --data_glob $G --shared_io"
python3 scripts/run_experiment.py --name loc_sio_K8 --K 8 $C --methods ens,btx@x8,btx@x64
python3 scripts/run_experiment.py --name loc_moe_K8 --K 8 $C --methods moe_flop
echo K8_DONE
python3 scripts/run_experiment.py --name loc_sio_K16 --K 16 $C --methods ens,btx@x64
python3 scripts/run_experiment.py --name loc_moe_K16 --K 16 $C --methods moe_flop@0.25
echo BTXK_DONE
