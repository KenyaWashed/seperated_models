"""Fit scaling curves for E2D-1.2B & scaling probe from committed results/e2d12b/*.json."""
import glob
import json
import math
import os


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_DIR = os.path.join(ROOT, "results", "e2d12b")

BASE_PARAMS_B = {
    "LFM2.5-230M": 0.23,
    "LFM2.5-350M": 0.35,
    "LFM2-350M": 0.35,
    "LFM2-700M": 0.70,
    "LFM2-1.2B": 1.17,
    "LFM2.5-1.2B-Base": 1.17,
    "LFM2.5-2.6B": 2.70,
}


def _load(name):
    p = os.path.join(RES_DIR, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def _fit_log_linear(xs, ys):
    """Fit y = a + b * log(x) by OLS; returns (a, b, r2)."""
    lx = [math.log(x) for x in xs]
    mx = sum(lx) / len(lx)
    my = sum(ys) / len(ys)
    sxx = sum((u - mx) ** 2 for u in lx)
    sxy = sum((u - mx) * (v - my) for u, v in zip(lx, ys))
    b = sxy / sxx if sxx > 0 else 0.0
    a = my - b * mx
    ss_tot = sum((v - my) ** 2 for v in ys)
    ss_res = sum((v - (a + b * u)) ** 2 for u, v in zip(lx, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return a, b, r2


def _hrm_mean(d):
    vals = [
        d["arc_challenge_acc_norm"],
        d["arc_easy_acc"],
        d["winogrande_acc"],
        d["boolq_acc"],
        d["mmlu_acc"],
        d["hellaswag_acc_norm"],
    ]
    return sum(vals) / len(vals)


def main():
    print("=== 1. LIGHT-BENCHMARK K-SCALING (LFM2-1.2B, 300-step proxy) ===")
    ta_pts, wudi_pts, knots_pts = [], [], []
    base_auto = os.path.join(ROOT, ".auto", "results", "base.json")
    if os.path.exists(base_auto):
        b = json.load(open(base_auto, encoding="utf-8"))
        print(f"K=1 (base): {b['score']:.4f} +- {b['std']:.4f}")
        ta_pts.append((1, b["score"]))
    for fn in ["e2d-cpu-sk-234-ta05.json", "e2d-cpu-sk-68-ta05.json", "e2d-cpu-sk-34-wudi.json",
               "e2d-cpu-sk-68-wudi.json", "e2d-cpu-sk-234-knots.json", "e2d-cpu-sk-68-knots.json",
               "e2d-cpu-sk-68-tascaled.json", "e2d-cpu-eval-k12.json"]:
        d = _load(fn)
        if not d:
            continue
        for k, v in d.get("resjson", {}).items():
            if "K" not in v:
                continue
            print(f"  {k:16s} K={v['K']:2d} merge={v.get('merge',''):9s} score={v['score']:.4f} +- {v['std']:.4f}")
            if v.get("merge") == "ta05":
                ta_pts.append((v["K"], v["score"]))
            elif v.get("merge") == "wudi":
                wudi_pts.append((v["K"], v["score"]))
            elif v.get("merge") == "knots":
                knots_pts.append((v["K"], v["score"]))
    if len(ta_pts) >= 3:
        ta_pts.sort()
        a, b, r2 = _fit_log_linear([x for x, _ in ta_pts], [y for _, y in ta_pts])
        print(f"  Fit TA05 (score vs log K): {a:.4f} + {b:.4f} * ln(K), R^2={r2:.4f}")
    if len(wudi_pts) >= 3:
        wudi_pts.sort()
        a, b, r2 = _fit_log_linear([x for x, _ in wudi_pts], [y for _, y in wudi_pts])
        print(f"  Fit WUDI (score vs log K): {a:.4f} + {b:.4f} * ln(K), R^2={r2:.4f}")
    if len(knots_pts) >= 3:
        knots_pts.sort()
        a, b, r2 = _fit_log_linear([x for x, _ in knots_pts], [y for _, y in knots_pts])
        print(f"  Fit KnOTS (score vs log K): {a:.4f} + {b:.4f} * ln(K), R^2={r2:.4f}")

    print("\n=== 1B. PAIRWISE COSINE INTERFERENCE & OSRM K=6 ===")
    sk_stats = _load("e2d-gpu-scale-k.json")
    if sk_stats and "interference_stats" in sk_stats.get("resjson", {}):
        for kn, st in sk_stats["resjson"]["interference_stats"].items():
            print(f"  std  {kn:4s} K={st['K']:2d}: mean_norm={st['mean_norm']:.4f} mean_abs_cos={st['mean_abs_cos']:.6f} max_abs_cos={st['max_abs_cos']:.6f}")
    osrm_stats = _load("e2d-gpu-osrm-k6.json")
    if osrm_stats and "osrm_k6_stats" in osrm_stats.get("resjson", {}):
        st = osrm_stats["resjson"]["osrm_k6_stats"]
        print(f"  osrm K6   K={st['K']:2d}: mean_norm={st['mean_norm']:.4f} mean_abs_cos={st['mean_abs_cos']:.6f} max_abs_cos={st['max_abs_cos']:.6f}")
    for fn in ["e2d-cpu-osrm-ta05.json", "e2d-cpu-osrm-wudi.json", "e2d-cpu-osrm-knots.json"]:
        d = _load(fn)
        if d:
            for k, v in d.get("resjson", {}).items():
                print(f"  osrm {k:14s} K={v['K']:2d} merge={v.get('merge',''):6s} score={v['score']:.4f} +- {v['std']:.4f}")

    print("\n=== 2. BASE SIZE LADDER (300-step proxy, light benchmark) ===")
    base_scores = {}
    for fn in ["e2d-cpu-base-small.json", "e2d-cpu-base-mid.json"]:
        d = _load(fn)
        if d:
            for k, v in d.get("resjson", {}).items():
                base_scores[k] = v["score"]
    if os.path.exists(base_auto):
        base_scores["LFM2-1.2B"] = json.load(open(base_auto, encoding="utf-8"))["score"]
    e2d_scores = {}
    sz = _load("e2d-cpu-eval-size.json")
    if sz:
        for k, v in sz.get("resjson", {}).items():
            e2d_scores[v["tag"]] = v["score"]
    sk234 = _load("e2d-cpu-sk-234-ta05.json")
    if sk234 and "K3_ta05" in sk234.get("resjson", {}):
        e2d_scores["LFM2-1.2B"] = sk234["resjson"]["K3_ta05"]["score"]
    size_pts = []
    for tag in ["LFM2.5-230M", "LFM2.5-350M", "LFM2-700M", "LFM2-1.2B"]:
        if tag in base_scores and tag in e2d_scores:
            p_b = BASE_PARAMS_B[tag]
            bs, es = base_scores[tag], e2d_scores[tag]
            print(f"  {tag:16s} ({p_b:.2f}B): base={bs:.4f} -> E2D={es:.4f} (delta={es - bs:+.4f})")
            size_pts.append((p_b, es))
    if len(size_pts) >= 3:
        a, b, r2 = _fit_log_linear([x for x, _ in size_pts], [y for _, y in size_pts])
        print(f"  Fit E2D vs log(Params_B): {a:.4f} + {b:.4f} * ln(P_B), R^2={r2:.4f}")

    print("\n=== 3. DENSE VS MOE & UPPER BASE LADDER (HRM visible 500) ===")
    moe = _load("e2d-gpu-scale-moe.json")
    if moe:
        for k, v in sorted(moe.get("resjson", {}).items()):
            print(f"  {k:20s} params={v['params']/1e9:.2f}B hrm_vis_mean={100*_hrm_mean(v):.2f}")
    s26 = _load("e2d-gpu-scale-26b.json")
    if s26:
        for k, v in sorted(s26.get("resjson", {}).items()):
            print(f"  {k:32s} params={v['params']/1e9:.2f}B hrm_vis_mean={100*_hrm_mean(v):.2f}")

    print("\n=== 4. FULL-BUDGET HRM RUNS ===")
    for fn in ["e2d-gpu-ord1.json", "e2d-gpu-ord2.json", "e2d-gpu-ord3.json",
               "e2d-gpu-confirm-k6.json", "e2d-gpu-confirm-lfm25-k6.json", "e2d-gpu-confirm-700m.json"]:
        d = _load(fn)
        if d:
            print(f"  [{fn}]")
            rj = d.get("resjson", {})
            for k, v in sorted(rj.items()):
                print(f"    {k:28s} mean={100*_hrm_mean(v):.2f} | "
                      f"AC={100*v['arc_challenge_acc_norm']:.1f} AE={100*v['arc_easy_acc']:.1f} "
                      f"WG={100*v['winogrande_acc']:.1f} BQ={100*v['boolq_acc']:.1f} "
                      f"MM={100*v['mmlu_acc']:.1f} HS={100*v['hellaswag_acc_norm']:.1f}")
            for k in sorted(rj.keys()):
                if k.endswith("_vis.eval.json"):
                    pref = k[:-len("_vis.eval.json")]
                    kh = pref + "_hid.eval.json"
                    if kh in rj:
                        m_vis, m_hid = 100 * _hrm_mean(rj[k]), 100 * _hrm_mean(rj[kh])
                        ks3 = pref + "_split3.eval.json"
                        msg = f"    POOLED vis+hid ({pref:14s}): {0.5*(m_vis+m_hid):.2f} (vis={m_vis:.2f}, hid={m_hid:.2f})"
                        if ks3 in rj:
                            m_s3 = 100 * _hrm_mean(rj[ks3])
                            msg += f" | 0-1999={0.25*m_vis + 0.25*m_hid + 0.5*m_s3:.2f} (split3={m_s3:.2f})"
                        print(msg)


if __name__ == "__main__":
    main()
