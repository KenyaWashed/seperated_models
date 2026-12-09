"""Toy-scale topology / bus stages as Kaggle CPU kernels (they survive cloud-container restarts and run in parallel).
Each kernel copies the shared byte corpus (private dataset <user>/e2d-toy-data = this repo's data/), runs
scripts/run_experiment.py for ONE run name with a subset of methods (each kernel includes its own reference wirings),
and prints the final res.json as a line 'RESJSON <name> {...}' so results can be read back from the kernel log.
  python scripts/kaggle/make_cpu_kernels.py --user <kaggle-username> [--only e2d-s39a,...]
  cd scripts/kaggle/kernels && for k in e2d-s39a ...; do kaggle kernels push -p $k; done"""
import argparse, json, os
p = argparse.ArgumentParser(); p.add_argument("--user", required=True); p.add_argument("--only", default="")
p.add_argument("--branch", default="ccr-930d032e-oleun3"); a = p.parse_args()
K8 = "--K 8 --d 32 --h 1 --T 1500 --H 600"
STAGES = {  # kernel -> (run name, args, methods)
    "e2d-s39a": ("s39_bus_K8", K8, "topo_none,topo_all,bus@8,abus@8"),
    "e2d-s39b": ("s39_bus_K8", K8, "topo_ring,bus@32,bus@2,abus@32"),
    "e2d-s38a": ("s4_K8", K8, "topo_none,topo_all,topo_hypercube,topo_bistar,topo_inheavy"),
    "e2d-s38b": ("s4_K8", K8, "topo_ring,topo_outheavy,topo_ring@loop2,topo_cycle,topo_cycle@loop2"),
    # fresh run names: every comparison stays inside the Kaggle environment (local vs Kaggle drift ~0.01 bpb)
    "e2d-s38c": ("s38_K8", K8, "topo_none,topo_all,topo_hypercube,topo_bistar"),
    "e2d-s38d": ("s38_K8", K8, "topo_ring,topo_inheavy,topo_outheavy,topo_ring@loop2,topo_cycle,topo_cycle@loop2"),
    "e2d-s39c": ("s39_bus_K8", K8, "topo_circ2,abus@16,abus@64,bus@64,topo_hypercube"),
    "e2d-s40a": ("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "topo_none,topo_all,topo_ring"),
    "e2d-s40b": ("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "topo_cycle,topo_circ2"),
    # multi-run kernels (list of runs, executed one after another in ONE CPU session)
    "e2d-s39c40b": [("s39_bus_K8", K8, "topo_circ2,abus@16,bus@64,abus@64"),
                    ("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "topo_cycle,topo_circ2")],
    # Stage 41: famous graph families + knowledge-graph wiring, same deterministic K=16 experts as s40_K16
    "e2d-s41": [("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "topo_tree,topo_debruijn,topo_smallworld,topo_scalefree,topo_kgsim2,topo_kgcomp2")],
    # Stage 42: sequential (boosting) vs independent experts, K=8, same healing
    # Stage 43: K=32 (merged width 1024), split in two kernels over the same deterministic experts
    "e2d-s43a": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "topo_none,topo_ring")],
    "e2d-s43b": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "topo_circ2,topo_all")],
    # Stage 44: does the BUS scale where all-to-all collapses (K=32)? and is the collapse a healing-budget effect?
    "e2d-s44a": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "bus@32,bus@64")],
    "e2d-s44b": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "abus@32")],
    "e2d-s44c": [("s44_K32_H1200", "--K 32 --d 32 --h 1 --T 1500 --H 1200", "topo_all,topo_ring")],
    # Stage 45: HYBRID local + global = full-rank ring links + a low-rank (attention) bus, same K=8 Kaggle experts as s39
    "e2d-s45a": [("s39_bus_K8", K8, "bus@16+ring,bus@32+ring")],
    "e2d-s45b": [("s39_bus_K8", K8, "abus@32+ring,bus@8+cycle")],
    # Stage 46: seed replication of the main K=8 claims (independent experts, seed 1)
    "e2d-s46": [("s46_seed1_K8", K8 + " --seed 1", "topo_none,topo_all,topo_ring,topo_hypercube,topo_bistar,topo_inheavy,bus@32")],
    # Stage 47: ITERATIVE REFINEMENT (diffusion / HRM inspired), same K=8 Kaggle experts as s39
    "e2d-s47a": [("s39_bus_K8", K8, "topo_none@sc2,topo_ring@sc2,topo_none@sc3")],  # answer-space refinement
    "e2d-s47b": [("s39_bus_K8", K8, "bus@32@loop2,bus@32@sc2")],                 # global bus + recurrence (HRM H/L)
    # Stage 48: DENOISING composition (expert dropout while healing) and robustness to a MISSING expert
    "e2d-s48a": [("s48_K8", K8 + " --miss", "ens,topo_ring,topo_ring@xdrop,topo_all")],
    "e2d-s48b": [("s48_K8", K8 + " --miss", "bus@32,bus@32@xdrop,topo_all@xdrop")],
    # Stage 49: K=32 at the LONG budget (H=1200): where do the bus and the circulant land next to all-to-all 1.837 / ring 1.880?
    "e2d-s49a": [("s44_K32_H1200", "--K 32 --d 32 --h 1 --T 1500 --H 1200", "bus@64")],
    "e2d-s49b": [("s44_K32_H1200", "--K 32 --d 32 --h 1 --T 1500 --H 1200", "topo_circ2")],
    # Stage 50: HEALING-BUDGET curves at K=8 (H=300 and H=1200; H=600 is s39/s38): which wiring wins at which budget?
    "e2d-s50a": [("s50_K8_H300", "--K 8 --d 32 --h 1 --T 1500 --H 300", "topo_none,topo_ring,bus@32,bus@64,topo_all")],
    "e2d-s50b": [("s50_K8_H1200", "--K 8 --d 32 --h 1 --T 1500 --H 1200", "topo_none,topo_ring,bus@32,bus@64,topo_all")],
    # Stage 51: bus scaling at K=16 (completes K=8/16/32), and the "recommended" efficient + robust composition
    "e2d-s51a": [("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "bus@32,bus@64")],
    "e2d-s51b": [("s48_K8", K8 + " --miss", "bus@64,bus@64@xdrop,abus@64@xdrop")],
    # Stage 52: how far does bus rank keep paying at large K? (bus@128 at K=32; attention bus at K=16)
    "e2d-s52a": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "bus@128")],
    "e2d-s52b": [("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "abus@64")],
    # Stage 53: does the wide bus (r=128) recover with the long budget (H=1200), as all-to-all did?
    "e2d-s53": [("s44_K32_H1200", "--K 32 --d 32 --h 1 --T 1500 --H 1200", "bus@128")],
    # Stage 54: seed replication of the K=32 headline (bus@64 vs all-to-all vs ring), H=600, independent experts (seed 1)
    "e2d-s54a": [("s54_K32_seed1", "--K 32 --d 32 --h 1 --T 1500 --H 600 --seed 1", "topo_none,bus@64")],
    "e2d-s54b": [("s54_K32_seed1", "--K 32 --d 32 --h 1 --T 1500 --H 600 --seed 1", "topo_all,topo_ring")],
    # Stage 55: MEAN bus (z / (K-1)) at K=32, H=600: does normalising the read fix the wide-bus (r=128) degradation?
    "e2d-s55a": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "mbus@128")],
    "e2d-s55b": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "mbus@64")],
    # Stage 56: bus read scaled by 1/sqrt(K-1) (between sum and mean), K=32, H=600
    "e2d-s56a": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "sbus@64")],
    "e2d-s56b": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "sbus@128")],
    # Stage 57: does the variance-preserving bus keep scaling? sbus@256 (H=600) and sbus@128 at the long budget (H=1200)
    "e2d-s57a": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "sbus@256")],
    "e2d-s57b": [("s44_K32_H1200", "--K 32 --d 32 --h 1 --T 1500 --H 1200", "sbus@128")],
    # Stage 58: is the variance-preserving read also better at small K? (K=8, same experts as s39: bus@64 2.0559, all 2.0261)
    "e2d-s58": [("s39_bus_K8", K8, "sbus@64,sbus@128")],
    # Stage 59: muP-style bus read scale 20/sqrt((K-1) r) (pbus): one rule for every K and rank?
    "e2d-s59a": [("s39_bus_K8", K8, "pbus@64,pbus@128,pbus@256")],
    "e2d-s59b": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "pbus@128")],
    # Stage 60: direct comparison with MoT (scaffold of target size + per-worker layer training) at E2D's phase-A FLOPs
    "e2d-s60": [("s60_mot_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "ens,heal_cross,dense_flop,mot@f0.5,mot@f0.25,bus@64")],
    # Stage 61: HOT-SWAP an expert (independent retrain, other seed) into healed compositions, with/without expert dropout
    "e2d-s61": [("s61_swap_K8", K8 + " --miss --swap", "ens,topo_ring,topo_ring@xdrop,topo_all,topo_all@xdrop,bus@64,abus@64@xdrop")],
    # Stage 62: GLOBAL WORKSPACE (persistent cross-layer shared stream). gws@r costs 2*K*r*d per layer, ~8x less than a
    # rank-r bus at d=32, so gws@512 ~ bus@64 in params (K=8 refs: bus@64 2.0559, pbus@256 1.9845, all 2.0261)
    "e2d-s62a": [("s39_bus_K8", K8, "gws@64,gws@256,gws@512")],
    "e2d-s62b": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "gws@1024")],  # params ~ sbus@128 (1.8875)
    # Stage 63: making hot-swap work: aligned replacement (old expert fine-tuned) vs independent + short connector re-heal
    "e2d-s63": [("s63_swap_K8", K8 + " --swap", "ens,topo_ring,topo_all,bus@64,abus@64@xdrop")],
    # Stage 64: WHERE should the bus read other experts? per-linear placement ablation (K=8, s39 experts; bus@64 all = 2.0559)
    "e2d-s64": [("s39_bus_K8", K8, "bus@64~qkv,bus@64~o,bus@64~fc,bus@64~pr,bus@64~qkv.o,bus@64~fc.pr")],
    # Stage 65: combine the design rules at K=32: muP-scaled bus on the MLP only, at higher rank (ref: pbus@128 all linears 1.8775)
    "e2d-s65": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "pbus@256~fc.pr,pbus@256~fc")],
    # Stage 66: K=64 experts (d=16 -> merged width 1024): does the muP bus still beat all-to-all, and how does the ring do?
    "e2d-s66a": [("s66_K64", "--K 64 --d 16 --h 1 --T 1500 --H 600", "topo_none,pbus@64")],
    "e2d-s66b": [("s66_K64", "--K 64 --d 16 --h 1 --T 1500 --H 600", "topo_all,topo_ring")],
    # Stage 67: muP bus at K=16 (completes K = 8/16/32/64 for the same read-scale rule; refs at K=16: all 1.9432, abus@64 1.9338)
    "e2d-s67": [("s40_K16", "--K 16 --d 32 --h 1 --T 1500 --H 600", "pbus@64,pbus@128")],
    # Stage 68: HEALING SCHEDULE for hierarchical E2D (K=4: pairs -> width 128, then -> 256). Equal FLOPs to flat H=600:
    # 2 pairs x H1 at 1/4 cost + H2 = 600 -> splits 600-300 (default), 200-500, 1000-100; plus flat references
    "e2d-s68": [("s68_hier_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "heal_full,heal_cross,hier@600-300,hier@200-500,hier@1000-100")],
    # Stage 69: the schedule suggested by Stage 68: heal pairs long, merge EXACTLY, then no / cross-only level-2 healing
    "e2d-s69": [("s68_hier_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "hier@1000-0,hierx@1000-100,hierx@800-200,hier@1200-0")],
    # Stage 70: HIERARCHICAL BUS at K=32: dense groups of g healed in parallel (width g*d), exact merge, muP bus across
    # groups. Refs (same s43_K32 experts): pbus@128 1.8775, all-to-all 2.0010 (H=600); all-to-all H=1200 1.837
    "e2d-s70a": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "hbus@4-150-450-128,hbus@2-150-450-128")],
    "e2d-s70b": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "hbus@4-300-300-128,hbus@8-150-300-128")],
    # Stage 71: DOMAIN-healed pairs (hierd): pairs heal only on their members' shards -> larger ensemble gain Delta?
    # refs (s68_hier_K4): hier@1200-0 1.8926 (Delta 0.073), heal_cross 1.9197
    "e2d-s71": [("s68_hier_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "hierd@1200-0,hierd@600-0,hier@600-0")],
    # Stage 72: muP bus + experts adapting at lr/10 (pbusf) vs frozen experts (pbus@128 1.8775); pbus@256 for the rank law
    "e2d-s72": [("s43_K32", "--K 32 --d 32 --h 1 --T 1500 --H 600", "pbusf@128,pbus@256")],
    # Stage 73: interpolate pair-healing data between all-data (hier, Delta 0.073) and own-domain (hierd, Delta 0.20):
    # does a mix minimise mean - Delta? refs: hier@1200-0 1.8926, hierd@1200-0 1.9084
    "e2d-s73": [("s68_hier_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "hierd25@1200-0,hierd50@1200-0")],
    # Stage 74: does "heal pairs long, merge exactly" scale to K=8 (d=64, width 512)? Equal FLOPs: 4 pairs x 2400 steps at
    # width 128 = 600 flat width-512 steps (dense cost ~ width^2)
    "e2d-s74": [("s74_K8_d64", "--K 8 --d 64 --h 2 --T 1500 --H 600", "heal_cross,hier@2400-0,hier@1200-0")],
    # Stage 75: THREE-level hierarchy at K=8 (d=64): pairs -> quads (healed) -> exact merge. Equal FLOPs (600):
    # H1/4 + H2/2 = 600. Ref: hier@2400-0 1.7324, flat heal_cross 1.8347 (s74_K8_d64)
    "e2d-s75": [("s74_K8_d64", "--K 8 --d 64 --h 2 --T 1500 --H 600", "hier3@1600-400,hier3@2000-200")],
    # Stage 76: does the hierarchical gain keep growing with K? K=16, d=64 (width 1024). Pair step = (2/16)^2 = 1/64 of a
    # flat step; 8 pairs x 4800 = 600 flat-equiv. Refs at K=4: +0.027; K=8: +0.102 (hier@2400-0 1.732 vs flat 1.835)
    "e2d-s76a": [("s76_K16_d64", "--K 16 --d 64 --h 2 --T 1500 --H 600", "heal_cross")],
    "e2d-s76b": [("s76_K16_d64", "--K 16 --d 64 --h 2 --T 1500 --H 600", "hier@4800-0,hier@2400-0")],
    # Stage 77: CO-DISTILLATION ROUNDS (federated E2D): phase A in 3 rounds; rounds 1-2 distil the previous round's exact
    # merge into each expert on its own shard. lambda=0 controls for the restarted schedule. Ref (R=1, same args):
    # s68_hier_K4 heal_cross 1.9197, hier@1200-0 1.8926
    "e2d-s77": [("s77_cd1", "--K 4 --d 64 --h 2 --T 1500 --H 600 --codist 3 --codist_w 1", "ens,heal_cross,hier@1200-0"),
                ("s77_cd0", "--K 4 --d 64 --h 2 --T 1500 --H 600 --codist 3 --codist_w 0", "ens,heal_cross,hier@1200-0")],
    # Stage 78: two NEW connector families at K=8 (s39 experts; refs all 2.0261, pbus@64 2.067, pbus@128 2.026, pbus@256 1.985):
    # gbus = pair-gated muP bus (learned continuous topology, +K^2 r scalars); lottery@p = magnitude-pruned unstructured
    # cross weights (p% of all-to-all; 38% ~ pbus@64 params) rewound to 0 and re-healed
    "e2d-s78": [("s39_bus_K8", K8, "gbus@64,gbus@128,lottery@38,lottery@10")],
    "e2d-s75b": [("s74_K8_d64", "--K 8 --d 64 --h 2 --T 1500 --H 600", "hier3@1600-400,hier3@2000-200")],  # rerun after the dispatch fix
    # Stage 79: SNAPSHOT E2D: each worker's T/2 checkpoint is a free extra member (8 members from 4 workers, 0 extra phase-A
    # FLOPs). hier pairs = (final, mid) of one worker. hier@600-0 (4 pairs x 600) = same FLOPs as K=4 hier@1200-0 (1.8926)
    "e2d-s79": [("s79_snap_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600 --snap", "ens,hier@600-0,hier@1200-0")],
    # Stage 80: DiLoCo baseline (the direct low-communication competitor) at E2D's total FLOPs, K=4 workers, width-256 dense.
    # Same run args as s68_hier_K4 (heal_cross 1.9197, hier@1200-0 1.8926). Domain shards (as E2D) and iid.
    "e2d-s80": [("s80_diloco_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "dense_flop,diloco@50,diloco@25,diloco@50@iid")],
    # Stage 81: BTX baseline (average non-FFN weights, FFNs -> top-2 MoE, fine-tune). Needs a shared seed: run with
    # --seed_steps 750 (Branch setting) next to E2D on the SAME seeded experts; plus naive BTX on independent experts (s68).
    # btx@x8 ~ E2D's heal FLOPs (a top-2 width-64 step costs ~1/8 of a width-256 step)
    "e2d-s81": [("s81_btx_seed_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600 --seed_steps 750", "ens,heal_cross,hier@1200-0,btx,btx@x8"),
                ("s68_hier_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "btx,btx@x8")],
    # Stage 82: SHARED RANDOM INIT (zero-cost inheritance): do experts that start from the same weights communicate better
    # through connectors? Same args as s68_hier_K4 (independent init: heal_cross 1.9197, hier@1200-0 1.8926)
    "e2d-s82": [("s82_sameinit_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600 --same_init", "ens,heal_cross,hier@1200-0,pbus@64")],
    "e2d-s83": [("s83_sharedio_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600 --shared_io", "ens,heal_cross,hier@1200-0,btx@x8")],
    "e2d-s84": [("s84_freezeemb_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600 --freeze_emb", "ens,heal_cross,hier@1200-0,pbus@64")],
    "e2d-s85": [("s85_frozenio_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600 --freeze_emb --freeze_head", "ens,heal_cross,hier@1200-0,pbus@64")],
    # Stage 86: fixed interfaces (frozen emb + head) at K=8, d=64. Ref s74: heal_cross 1.8347, hier@2400-0 1.7324
    "e2d-s86": [("s86_frozenio_K8", "--K 8 --d 64 --h 2 --T 1500 --H 600 --freeze_emb --freeze_head", "ens,heal_cross,hier@2400-0")],
    # Stage 87: fixed interfaces at K=16 d=64. Ref s76b (independent): hier@4800-0 1.5867, hier@2400-0 1.7041
    "e2d-s87": [("s87_frozenio_K16", "--K 16 --d 64 --h 2 --T 1500 --H 600 --freeze_emb --freeze_head", "hier@4800-0,hier@2400-0")],
    # Stage 88: zero-cost inheritance + BTX at K=8 d=64 (refs: s74 indep heal_cross 1.8347 / hier 1.7324; s86 frozen IO hier 1.6978)
    "e2d-s88": [("s88_sharedio_K8", "--K 8 --d 64 --h 2 --T 1500 --H 600 --shared_io", "ens,heal_cross,hier@2400-0,btx@x8")],
    # Stage 89: equal-FLOP BTX at K=8 (btx@x8 used ~21% of E2D healing FLOPs; x40 ~ equal). Eval curve gives x8..x40.
    "e2d-s89": [("s89_sharedio_K8_btx40", "--K 8 --d 64 --h 2 --T 1500 --H 600 --shared_io", "btx@x40")],
    # Stage 90: seed-1 replication of the fixed-interface result at d=64 (seed 0: indep hier 1.8926, frozen IO 1.8403)
    "e2d-s90": [("s90_indep_K4_s1", "--K 4 --d 64 --h 2 --T 1500 --H 600 --seed 1", "heal_cross,hier@1200-0"), ("s90_frozenio_K4_s1", "--K 4 --d 64 --h 2 --T 1500 --H 600 --seed 1 --freeze_emb --freeze_head", "heal_cross,hier@1200-0")],
    # Stage 91: token-efficiency baseline: ONE small d=64 model trained for all the FLOPs (phase A + healing). Refs:
    # K=4: frozen IO hier 1.840, BTX(shared) 1.805; K=8: BTX@x40 1.588, frozen IO hier 1.698
    "e2d-s91": [("s91_small_K4", "--K 4 --d 64 --h 2 --T 1500 --H 600", "small_flop"), ("s91_small_K8", "--K 8 --d 64 --h 2 --T 1500 --H 600", "small_flop")],
    # Stage 92: equal-FLOP BTX on INDEPENDENT experts at K=8 (does the free shared init matter for a long fine-tune?). Ref s89 (shared) 1.588
    "e2d-s92": [("s92_indep_K8_btx40", "--K 8 --d 64 --h 2 --T 1500 --H 600", "btx@x40")],
    # Stage 93: compute-optimal single small model at the K=16 budget (0.6x of 177600 steps, curve). Ref E2D frozen IO hier 1.559
    "e2d-s93": [("s93_small_K16", "--K 16 --d 64 --h 2 --T 1500 --H 600", "small_flop@0.6")],
    # Stage 94: BTX at K=16 (shared_io), x40 fine-tune (~1/4 of E2D healing FLOPs at K=16). Ref E2D frozen IO hier 1.559
    "e2d-s94": [("s94_sharedio_K16_btx40", "--K 16 --d 64 --h 2 --T 1500 --H 600 --shared_io", "btx@x40")],
    # Stage 95: BTX on experts sharing a frozen embedding AND a frozen head (local: -0.03 bpb vs shared emb only). Ref s89 1.588
    "e2d-s95": [("s95_sharedioh_K8_btx40", "--K 8 --d 64 --h 2 --T 1500 --H 600 --shared_io --freeze_head", "btx@x40")],
    # Stage 96: seed-1 replication of the best result (E2D frozen IO K=16 hier 1.559; single small model 1.678)
    "e2d-s96": [("s96_frozenio_K16_s1", "--K 16 --d 64 --h 2 --T 1500 --H 600 --seed 1 --freeze_emb --freeze_head", "hier@4800-0")],
    # Stage 97: BTX at K=16 with a longer fine-tune (x60 = 36k steps, ~half of E2D's healing FLOPs; 12 h kernel limit). s94 x40: 1.577
    "e2d-s97": [("s97_sharedio_K16_btx60", "--K 16 --d 64 --h 2 --T 1500 --H 600 --shared_io", "btx@x60")],
    # Stage 98: single small model with the FULL K=16 budget (s93 had 60%: 1.678, flat) to remove that caveat
    "e2d-s98": [("s98_small_K16_full", "--K 16 --d 64 --h 2 --T 1500 --H 600", "small_flop")],
    # Stage 99/100: CONTROL for BTX at d=64 - the same top-2 MoE trained FROM SCRATCH on all data (local d=32 K=8: MoE 1.762
    # beats BTX 1.816). K=8 full budget (refs: BTX x40 1.588, E2D 1.698, single 1.697); K=16 20% of budget (refs 1.559-1.562)
    "e2d-s99": [("s99_moe_K8", "--K 8 --d 64 --h 2 --T 1500 --H 600 --shared_io", "moe_flop")],
    "e2d-s100": [("s100_moe_K16", "--K 16 --d 64 --h 2 --T 1500 --H 600 --shared_io", "moe_flop@0.2")],
    # Stage 101: does the batch penalty of independent workers shrink with budget? MoE from scratch, 4x the K=8 d=32 budget,
    # batch x1 / x8 / x2 (local 1x budget: 1.762 / 1.846 / 1.776; 8 independent workers + BTX 1.816)
    "e2d-s102": [("s102_dl8_K8", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io --data_dir data_s8", "ens,moe_flop,small_flop,btx@x64")],
    "e2d-s103": [("s103_dl2_K8", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io --data_dir data_s2", "ens,moe_flop,btx@x64")],
    "e2d-s104": [("s104_dl4_K8", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io --data_dir data_s4", "ens,moe_flop,btx@x64")],
    # multi-seed core table (d=32, K=8, equal FLOPs): joint MoE / BTX / single small (shared IO) and E2D hier (frozen IO)
    "e2d-s105": [("s105_core_seed1", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io --seed 1", "moe_flop,btx@x64,small_flop"),
                 ("s105_e2d_seed1", "--K 8 --d 32 --h 1 --T 800 --H 300 --freeze_emb --freeze_head --seed 1", "hier@1200-0")],
    "e2d-s106": [("s106_core_seed2", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io --seed 2", "moe_flop,btx@x64,small_flop"),
                 ("s106_e2d_seed2", "--K 8 --d 32 --h 1 --T 800 --H 300 --freeze_emb --freeze_head --seed 2", "hier@1200-0")],
    # degree rule on a second corpus (TeX, dataset <user>/e2d-tex-data); predictions pre-registered in RESEARCH_LOG
    "e2d-s107": [("s107_tex_K8", "--K 8 --d 32 --h 1 --T 1500 --H 600", "ens,topo_none,topo_all,topo_cycle,topo_ring")],
    "e2d-s108": [("s108_tex_K8", "--K 8 --d 32 --h 1 --T 1500 --H 600", "topo_hypercube,topo_circ2,topo_circ3")],
    # the core equal-FLOP table on the second corpus (TeX)
    "e2d-s109": [("s109_tex_core", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io", "moe_flop,btx@x64,small_flop")],
    "e2d-s110": [("s110_tex_e2d", "--K 8 --d 32 --h 1 --T 800 --H 300 --freeze_emb --freeze_head", "hier@1200-0")],
    # seed 1 of the d=64 K=8 tie (seed 0: joint MoE 1.596, BTX@x40 shared 1.588)
    "e2d-s111": [("s111_moe_K8_seed1", "--K 8 --d 64 --h 2 --T 1500 --H 600 --shared_io --seed 1", "moe_flop")],
    "e2d-s112": [("s112_btx_K8_seed1", "--K 8 --d 64 --h 2 --T 1500 --H 600 --shared_io --seed 1", "btx@x40")],
    # seed 1 of the only setting where composition wins (d=64 K=16; seed 0: MoE@0.2 1.586, BTX@x60 1.562, E2D 1.559/1.567)
    "e2d-s113": [("s113_moe_K16_seed1", "--K 16 --d 64 --h 2 --T 1500 --H 600 --shared_io --seed 1", "moe_flop@0.2")],
    "e2d-s114": [("s114_btx_K16_seed1", "--K 16 --d 64 --h 2 --T 1500 --H 600 --shared_io --seed 1", "btx@x60")],
    # NEW DIRECTION: better communication during phase A = DiLoCo outer optimizer (Nesterov) on the shared weights,
    # FFNs private, then BTX. Refs (d=32 K=8): no comm 1.798+-.016, plain averaging R=16 1.825 / R=4 1.848, joint MoE 1.772.
    "e2d-s115": [("s115_diloco_R16", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io --sync 16 --outer_lr 0.7 --outer_mom 0.9", "ens,btx@x64"),
                 ("s115_diloco_R4", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io --sync 4 --outer_lr 0.7 --outer_mom 0.9", "ens,btx@x64")],
    "e2d-s101": [("s101_moe_K8_4x", "--K 8 --d 32 --h 1 --T 800 --H 300 --shared_io", "moe_flop@4,moe_flop@4@b8,moe_flop@4@b2")],
    "e2d-s42": [("s42_indep_K8", K8, "ens,heal_cross,topo_ring"), ("s42_boost_K8", K8 + " --boost", "ens,heal_cross,topo_ring")],
}
only = set(filter(None, a.only.split(",")))
for k, runs in STAGES.items():
    if only and k not in only: continue
    runs = runs if isinstance(runs, list) else [runs]
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", k); os.makedirs(d, exist_ok=True)
    open(f"{d}/run.py", "w").write(f'''import os, subprocess, json, glob
def sh(c): print("+", c, flush=True); subprocess.run(c, shell=True, check=False)
sh("git clone -q --depth 1 -b {a.branch} https://github.com/KenyaWashed/seperated_models /kaggle/tmp_e2d")
os.chdir("/kaggle/tmp_e2d"); os.makedirs("data", exist_ok=True)
src = (glob.glob("/kaggle/input/**/train.bin", recursive=True) or [""])[0]; print("corpus", src, flush=True)
sh(f"cp {{os.path.dirname(src)}}/* data/")
for n_ in sorted({{a_.split("data_s")[1].split()[0] for _, a_, _ in {[list(r_) for r_ in runs]!r} if "data_s" in a_}}): sh(f"python scripts/make_subcorpus.py data data_s{{n_}} {{n_}}")
RUNS = {[list(r_) for r_ in runs]!r}
for name, args, meths in RUNS:
    sh(f"python scripts/run_experiment.py --name {{name}} {{args}} --methods {{meths}}")
    try: print("RESJSON", name, json.dumps(json.load(open(f"results/{{name}}/res.json"))), flush=True)
    except Exception as ex: print("NORES", name, ex, flush=True)
sh("cp -r results /kaggle/working/"); print("CPU_STAGE_DONE")
''')
    json.dump({"id": f"{a.user}/{k}", "title": k, "code_file": "run.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
               "dataset_sources": [f"{a.user}/" + ("e2d-tex-data" if k in ("e2d-s107", "e2d-s108", "e2d-s109", "e2d-s110") else "e2d-toy-data")], "competition_sources": [], "kernel_sources": [], "model_sources": []},
              open(f"{d}/kernel-metadata.json", "w"), indent=1)
    print("wrote", k)
