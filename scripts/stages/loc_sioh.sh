#!/bin/bash
# BTX on experts that share BOTH a frozen embedding and a frozen head (same init); refs loc_sio_s1 / loc_sio_K8 btx@x8
set -f; cd "$(dirname "$0")/../.."
G='/usr/lib/python3.13/**/*.py'
python3 scripts/run_experiment.py --name loc_sioh_s1 --K 4 --d 32 --L 4 --h 1 --T 800 --H 300 --seed 1 --data_glob "$G" --shared_io --freeze_head --methods ens,btx@x8
python3 scripts/run_experiment.py --name loc_sioh_K8 --K 8 --d 32 --L 4 --h 1 --T 800 --H 300 --data_glob "$G" --shared_io --freeze_head --methods ens,btx@x8
echo SIOH_DONE
