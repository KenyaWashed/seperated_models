"""Table of the toy results: task bpb (prose test) and web bpb, mean over seeds, with the per-seed difference to the
best single member (instr) and to the fine-tune control (ctl_ft_task). Lower bpb is better."""
import json, glob, os, collections
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
ARMS = ["base", "instr", "merge", "conn_web", "conn_task", "conn_kd_web", "conn_kd_task", "gate_task", "gate_kd_web",
        "gate_kd_task", "ctl_ft_task", "ctl_kd_web", "ctl_kd_task", "teacher"]
by = collections.defaultdict(list)
for f in sorted(glob.glob(f"{RES}/heal_s*_h*.json")):
    r = json.load(open(f)); by[r["pre"]].append(r)
for pre, rs in sorted(by.items(), reverse=True):
    print(f"\n## members trained {pre} steps, healing 200 steps, seeds {[r['seed'] for r in rs]}")
    print("| arm | task bpb (mean) | vs instr, per seed | vs ctl_ft_task, per seed | web bpb (mean) |")
    print("|---|---|---|---|---|")
    for a in ARMS:
        if not all(a in r for r in rs): continue
        t = [r[a]["task"] for r in rs]; w = [r[a]["web"] for r in rs]
        di = " / ".join(f"{r[a]['task'] - r['instr']['task']:+.4f}" for r in rs)
        dc = " / ".join(f"{r[a]['task'] - r['ctl_ft_task']['task']:+.4f}" for r in rs) if all("ctl_ft_task" in r for r in rs) else ""
        print(f"| {a} | {sum(t)/len(t):.4f} | {di} | {dc} | {sum(w)/len(w):.4f} |")
