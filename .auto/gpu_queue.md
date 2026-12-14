# GPU queue (not run; for the user to run later)
1. Confirm the CPU gains at d=64, K=16 (Kaggle scale). Command: python scripts/run_experiment.py --name gq_lr --K 16 --d 64 --L 4 --h 2 --shared_io --lr 0.006 --hlr 0.002 --methods hier@600-0
   Why: lr 6e-3 and hlr 2e-3 each beat baseline by 4-7% at d=32; larger models usually want lower lr, so it may not transfer.
   Expect: smaller gain (0-3%); if it turns negative, keep lr 3e-3 at d=64.
2. lr sweep {1.5e-3, 3e-3, 6e-3, 1.2e-2} x hlr {1e-3, 2e-3, 4e-3} at d=32 (cheap, could also run on CPU, ~4 min each). Why: lr 1.5e-3 gave 2.72 (worse), 6e-3 gave 2.36 (better); the optimum is not bracketed.
3. Original BoolQ goal (LFM2.5-1.2B, 200 steps): needs GPU and the pilot code, which is not on main. Awaiting the baseline command.
