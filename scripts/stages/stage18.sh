#!/bin/bash
# Stage 18: cross-then-full healing (c2f) vs heal_cross / heal_full, equal H
cd "$(dirname "$0")/../.."
until grep -q QUEUE17_DONE logs/stage17.out 2>/dev/null; do sleep 60; done
python3 scripts/run_experiment.py --name s1_domain --K 4 --d 64 --T 1500 --H 600 --methods c2f,c2f@f0.25
python3 scripts/run_experiment.py --name s4_T6000 --K 4 --d 64 --T 6000 --H 600 --methods c2f
echo QUEUE18_DONE
