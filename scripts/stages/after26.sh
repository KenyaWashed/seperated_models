#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q QUEUE26_DONE logs/stage26.out 2>/dev/null; do sleep 30; done
bash scripts/stages/stage27.sh
