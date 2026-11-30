#!/bin/bash
cd "$(dirname "$0")/../.."
until grep -q MASTER_DONE logs/master.out; do sleep 30; done
bash scripts/stages/stage26.sh
