#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q "dense_flop@lr5e-4:" results/b_ptb/log.txt 2>/dev/null; do sleep 60; done
python3 benchmarks/evaluate.py results/b_ptb data_ptb ptb
until grep -q QUEUE23_DONE logs/stage23.out; do sleep 60; done
python3 benchmarks/evaluate.py results/b_wt2 data_wt2 wt2
echo EVAL23_DONE
