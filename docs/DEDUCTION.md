# Deduction: ProofWriter and program-written problems

Zero-shot log-likelihood over three answers (True / False / Unknown; chance 33.3%), 500 items each.
- ProofWriter: tasksource/proofwriter test, open-world (OWA) questions at proof depth 3.
- dedgen: problems from e2d/deduction.py with held-out names and attributes and longer chains (depth 6-8).

| Model | ProofWriter depth-3 | dedgen (depth 6-8, unseen vocabulary) |
|---|---|---|
| LFM2-1.2B (base) | 39.0 | 37.4 |
| E2D: KnOTS-TIES | 65.0 | 41.8 |
| **E2D-1.2B (KnOTS-TIES + Depth-MOPD)** | 64.4 | 45.6 |

No branch saw any deduction data, yet the composed models gain about +25 points on ProofWriter depth 3 over the base
(39.0 -> 64.4-65.0) and +4-8 points on the longer generated problems. The likely source is the reading branch (BoolQ:
true/false questions over a passage), which teaches the passage-question-answer format these problems share.
Pending: multi-task control row; after the Kaggle GPU reset, the 4-branch model with a branch trained on program-written
deduction problems (arXiv 2612.04365 adapted to E2D's modular setting: the old branches are not retrained).
