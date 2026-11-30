#!/bin/bash
cd "$(dirname "$0")/../.."
python3 scripts/run_experiment.py --name s1_domain --T 1500 --H 600 --methods heal_cross@hlr3e-4,heal_cross@hlr3e-3,heal_full@hlr3e-4,heal_full@hlr3e-3
python3 scripts/run_experiment.py --name s4_T6000 --T 6000 --H 600 --methods heal_cross@hlr3e-4,heal_cross@hlr3e-3
echo QUEUE13_DONE
