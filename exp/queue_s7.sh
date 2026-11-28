#!/bin/bash
cd "$(dirname "$0")/.."
until grep -q QUEUE6_DONE results_s6.out; do sleep 30; done
python3 exp/run.py --name s1_domain --T 1500 --H 600 --methods grow1
echo QUEUE7_DONE
