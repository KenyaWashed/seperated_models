#!/bin/bash
# rerun the width-pruning heal killed by OOM (before the micro-batch fix)
cd "$(dirname "$0")/../.."
until grep -q QUEUE34_DONE logs/stage34.out 2>/dev/null; do sleep 60; done
python3 scripts/decompose/heal_d2t.py --model HuggingFaceTB/SmolLM2-135M --config w:0.5 --steps 300 --eval_tokens 16384 --threads 3
echo QUEUE34B_DONE
