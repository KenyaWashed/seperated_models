#!/bin/bash
# Stage 34b: D2T vs width pruning AFTER equal KD healing (SmolLM2-135M, ~50% MLP, 300 steps x 2k tokens). One job at a time.
cd "$(dirname "$0")/../.."
for c in w:0.5 K4:cycle:h16 K2:none:h16 K4:cycle:rand:h16 w:0.514; do
  python3 scripts/decompose/heal_d2t.py --model HuggingFaceTB/SmolLM2-135M --config $c --steps 300 --eval_tokens 16384 --threads 3
done
echo QUEUE34_DONE
