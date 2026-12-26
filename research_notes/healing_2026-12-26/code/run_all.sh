#!/bin/bash
# two seeds in parallel, 2 threads each; saturated regime (PRE=3000) first, then fresh members (PRE=400); H=200 healing steps
cd "$(dirname "$0")"
for s in 0 1; do
  ( TH=2 python3 -I heal_toy.py $s 3000 200 && TH=2 python3 -I heal_toy.py $s 400 200 ) > ../results/log_s$s.txt 2>&1 &
done
wait
