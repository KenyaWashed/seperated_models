#!/bin/bash
# Stage 23: standard NLP benchmarks (PTB, WikiText-2). K=4 workers x d=128 -> width-512 (~13M params),
# every worker sees the full (small) benchmark with its own seed; final models saved for test/BLiMP eval.
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name b_ptb --data_dir data_ptb --K 4 --d 128 --h 2 --T 4000 --H 1200 --shard all --save --methods ens,heal_cross,heal_diag,dense_flop@lr5e-4
python3 scripts/run_experiment.py --name b_wt2 --data_dir data_wt2 --K 4 --d 128 --h 2 --T 6000 --H 1200 --shard all --save --methods ens,heal_cross,heal_diag,dense_flop@lr5e-4
echo QUEUE23_DONE
