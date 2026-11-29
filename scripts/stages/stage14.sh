#!/bin/bash
cd "$(dirname "$0")/../.."
A="--data_dir data_tex"
python3 scripts/run_experiment.py --name s14_tex_T6000 $A --T 6000 --H 600 --methods ens,heal_cross,heal_diag,heal_full,dense_flop,grow1
echo QUEUE14_DONE
