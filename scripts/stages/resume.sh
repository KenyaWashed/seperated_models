#!/bin/bash
# restart-safe chain after a container restart: Stage 31 tail -> Stage 32 -> PTB dense queue (methods already in res.json are skipped)
cd "$(dirname "$0")/../.."
scripts/stages/stage31.sh >> logs/stage31.out 2>&1
scripts/stages/stage32.sh >> logs/stage32.out 2>&1
scripts/stages/queue.sh >> logs/queue.out 2>&1
