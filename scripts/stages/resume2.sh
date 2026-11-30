#!/bin/bash
# Restart-safe SEQUENTIAL chain after the Mon 08:32 container restart (one memory-heavy job at a time).
# Finished methods/configs are skipped (res.json / healed_ppl), so re-running this is safe.
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s33_role_K4 --K 4 --d 64 --h 2 --T 1500 --H 600 --generalist 1 \
  --methods ens,topo_none,topo_star,topo_hubin,topo_hubout,topo_ring,topo_all >> logs/stage33.out 2>&1
echo QUEUE33_DONE >> logs/stage33.out
grep -q QUEUE35_DONE logs/stage35.out 2>/dev/null || scripts/stages/stage35.sh >> logs/stage35.out 2>&1
grep -q QUEUE38_DONE logs/stage38.out 2>/dev/null || scripts/stages/stage38.sh >> logs/stage38.out 2>&1
for c in K2:none:h16 K4:cycle:rand:h16 w:0.514 w:0.5; do
  python3 scripts/decompose/heal_d2t.py --model HuggingFaceTB/SmolLM2-135M --config $c --steps 300 --eval_tokens 16384 --threads 4 >> logs/stage34.out 2>&1
done
echo RESUME2_DONE
