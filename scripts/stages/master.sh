#!/bin/bash
# Sequential master queue (restart-safe: run_experiment skips methods already in res.json)
cd "$(dirname "$0")/../.."
bash scripts/stages/stage24.sh
[ -f scripts/stages/stage25.sh ] && bash scripts/stages/stage25.sh
python3 scripts/run_experiment.py --name b_ptb --data_dir data_ptb --K 4 --d 128 --h 2 --T 4000 --H 1200 --shard all --save --methods dense_flop@lr5e-4
python3 benchmarks/evaluate.py results/b_ptb data_ptb ptb
echo MASTER_DONE
