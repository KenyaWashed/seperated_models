#!/bin/bash
# Restart-safe research queue: every step skips work already recorded in results/*/res.json.
# Relaunch after a container restart with:  setsid nohup scripts/stages/queue.sh > logs/queue.out 2>&1 &
cd "$(dirname "$0")/../.."
bash scripts/stages/stage26.sh
bash scripts/stages/stage27.sh
python3 scripts/run_experiment.py --name b_ptb --data_dir data_ptb --K 4 --d 128 --h 2 --T 4000 --H 1200 --shard all --save --methods dense_flop@lr5e-4
python3 benchmarks/evaluate.py results/b_ptb data_ptb ptb
echo QUEUE_ALL_DONE
