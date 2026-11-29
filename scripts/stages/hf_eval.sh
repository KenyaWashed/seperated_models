#!/bin/bash
cd "$(dirname "$0")/../.."
THREADS=2 python3 benchmarks/eval_hf.py openai-community/gpt2 data_ptb ptb
THREADS=2 BLIMP=0 python3 benchmarks/eval_hf.py openai-community/gpt2 data_wt2 wt2
echo HF_DONE
