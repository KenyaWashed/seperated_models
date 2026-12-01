#!/bin/bash
# Stage 35: WIDTH x DEPTH-RECURRENCE. E2D width merge + HRM-style weight reuse (block stack looped R times, zero-init
# per-layer gates: exact function at init). Same params as E2D; R x compute per token.
cd "$(dirname "$0")/../.."
until grep -q QUEUE33_DONE logs/stage33.out 2>/dev/null; do sleep 60; done
python3 scripts/run_experiment.py --name s1_domain --K 4 --d 64 --h 2 --T 1500 --H 600 --methods heal_cross@loop2,heal_cross@loop3
python3 scripts/run_experiment.py --name s4_K8 --K 8 --d 32 --h 1 --T 1500 --H 600 --methods heal_cross,heal_cross@loop2
echo QUEUE35_DONE
