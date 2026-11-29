# Running E2D on free Kaggle sessions

1. **Phase A (K independent sessions, in any order):** in session k run
   `python scripts/kaggle/train_worker.py --k <k> --K 4 --steps 6000 --out expert<k>.pt`,
   then save `expert<k>.pt` as a Kaggle Dataset. The sessions never talk to each other.
2. **Phase B (one session):** attach the K datasets and run
   `python scripts/kaggle/merge_and_heal.py --experts /kaggle/input/*/expert*.pt --steps 2400 --mode full`.

Both scripts use CUDA automatically when available (Kaggle T4/P100), else CPU.
