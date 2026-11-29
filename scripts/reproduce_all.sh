#!/bin/bash
# Reproduce every experiment in the paper, in order (CPU: ~10h total; a Kaggle GPU is much faster).
set -e; cd "$(dirname "$0")/.."
python3 scripts/run_experiment.py --name s1_domain --T 1500 --H 600 --methods ens,heal_full,heal_cross,dense_H,dense_flop,dense_G,heal_diag,heal_lr8,heal_lr32,dense_flop@lr1e-3,dense_flop@lr6e-3,dense_long@x5,heal_dlr8,heal_dlr32,grow1,hier,hierc,heal_cross@hlr3e-4,heal_cross@hlr3e-3,heal_full@hlr3e-4,heal_full@hlr3e-3
mkdir -p results/s3_long; cp results/s1_domain/small*.pt results/s3_long/
python3 scripts/run_experiment.py --name s3_long --T 1500 --H 2400 --methods heal_cross,heal_full,dense_flop
python3 scripts/run_experiment.py --name s3_iid --shard random --T 1500 --H 600 --methods ens,heal_cross,heal_diag,heal_full
python3 scripts/run_experiment.py --name s3_seed1 --seed 1 --T 1500 --H 600 --methods ens,heal_cross,heal_diag,dense_flop
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --methods ens,heal_cross,heal_full
mkdir -p results/s6_T6000_long results/s8_grow1_T6000; cp results/s4_T6000/small*.pt results/s6_T6000_long/; cp results/s4_T6000/small*.pt results/s8_grow1_T6000/
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods ens,heal_cross,heal_diag,dense_flop
python3 scripts/run_experiment.py --name s3_long --T 1500 --H 2400 --methods heal_dlr32
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --methods dense_flop,heal_diag
python3 scripts/run_experiment.py --name s6_T6000_long --T 6000 --H 2400 --methods heal_full,dense_flop
python3 scripts/run_experiment.py --name s8_branch --seed_steps 1500 --shard random --T 1500 --H 600 --methods ens,heal_cross,heal_full,heal_diag
python3 scripts/run_experiment.py --name s8_grow1_T6000 --T 6000 --H 600 --methods grow1
python3 scripts/run_experiment.py --name s9_T3000 --T 3000 --H 600 --methods ens,heal_cross,heal_full,heal_diag,grow1,dense_flop
python3 scripts/run_experiment.py --name s10_T12000 --T 12000 --H 600 --methods ens,heal_cross,heal_diag,dense_flop,grow1
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --H1 600 --H2 300 --methods hier
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --H1 600 --H2 300 --methods hierc
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --methods heal_cross@hlr3e-4,heal_cross@hlr3e-3
python3 scripts/run_experiment.py --name s14_tex_T6000 --data_dir data_tex --data_glob "/usr/share/texlive/texmf-dist/tex/latex/**/*.sty" --T 6000 --H 600 --methods ens,heal_cross,heal_diag,heal_full,dense_flop,grow1
for f in analysis/*.py; do python3 $f; done; make -C paper

