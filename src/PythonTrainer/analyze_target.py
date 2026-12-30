"""Follow-up #2 analysis (target_plan.md). Uses the frozen analysis functions unchanged.

    python analyze_target.py --pilot                  # pilot rule (no Evolved Champion / Mentor data)
    python analyze_target.py --check-only             # integrity, no scores by group
    python analyze_target.py --dir runs/target/freeze_v1 --small 1
"""

import argparse
import glob
import json
import math
import os

from analyze_study2 import load_runs, mean, var, t_crit, welch_james
import numpy as np

EC, ME = "evolved_champion", "mentor"
NORMAL = 1000


def cells_by_sync(root, seeds):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "ts*"))):
        ts = int(os.path.basename(d)[2:])
        for (learner, role), runs in load_runs(d, seeds).items():
            out[(ts, role)] = runs
    return out


def vals(cells, key, measure="M2"):
    return [r[measure] for _, r in sorted(cells.get(key, {}).items()) if measure in r]


def contrast(cells, small, measure="M2"):
    """D = [EC-ME](refresh 1000) - [EC-ME](refresh `small`), Welch-James + Welch 95% CI (as analyze_study3)."""
    g = [vals(cells, k, measure) for k in [(NORMAL, EC), (NORMAL, ME), (small, EC), (small, ME)]]
    wj = welch_james(g, np.array([[1.0, -1.0, -1.0, 1.0]]))
    v = [var(x) / len(x) for x in g]
    d = mean(g[0]) - mean(g[1]) - mean(g[2]) + mean(g[3])
    se = math.sqrt(sum(v))
    df = sum(v) ** 2 / sum(vi ** 2 / (len(x) - 1) for vi, x in zip(v, g))
    return {"D": d, "lo": d - t_crit(df) * se, "hi": d + t_crit(df) * se, **wj,
            "gap_normal": mean(g[0]) - mean(g[1]), "gap_small": mean(g[2]) - mean(g[3])}


def check(root, seeds):
    print("Integrity check (no scores by group)")
    for d in sorted(glob.glob(os.path.join(root, "ts*"))):
        infos = [json.load(open(p)) for p in glob.glob(os.path.join(d, "*_target_info.json"))]
        ts = int(os.path.basename(d)[2:])
        bad = [i["tag"] for i in infos if i["target_sync"] != ts or set(i["agents_built_with"]) != {ts}
               or not i["finished"]]
        n = len(glob.glob(os.path.join(d, "*_final_eval.csv")))
        print(f"  ts{ts}: {n} finished runs, target_info files {len(infos)}, manipulation problems {len(bad)}")


def pilot(root):
    print("Pilot (Randomizer, seeds 900-902, 10k episodes): P = mean health lead vs the Original, "
          "checkpoints 5,000-10,000")
    P = {}
    for d in sorted(glob.glob(os.path.join(root, "ts*")), key=lambda d: -int(os.path.basename(d)[2:])):
        ts = int(os.path.basename(d)[2:])
        runs = [r for c in load_runs(d, {900, 901, 902}).values() for r in c.values()]
        if not runs:
            continue
        per = [mean(r["curve"][19:40]) for r in runs]
        P[ts] = mean(per)
        print(f"  refresh every {ts:>4} steps: P {P[ts]:+.2f}  (per seed {', '.join(f'{x:+.2f}' for x in per)})")
    if NORMAL not in P or P[NORMAL] <= 0:
        print("  Rule: normal P is not > 0 -> stop and revise the design")
        return
    ok = [ts for ts in sorted(P) if ts != NORMAL and P[ts] > 0 and P[ts] >= 0.5 * P[NORMAL]]
    print(f"  Rule: smallest refresh interval with P > 0 and P >= half of normal -> "
          f"{ok[0] if ok else 'none (stop and revise)'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("runs", "target", "main"))
    ap.add_argument("--small", type=int, default=1, help="refresh interval compared with 1000")
    ap.add_argument("--seeds", default="90-149")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    a = ap.parse_args()
    if a.pilot:
        pilot(os.path.join("runs", "target", "pilot"))
        return
    lo, hi = (int(x) for x in a.seeds.split("-"))
    seeds = set(range(lo, hi + 1))
    if a.check_only:
        check(a.dir, seeds)
        return
    cells = cells_by_sync(a.dir, seeds)
    for ts in (NORMAL, a.small):
        for role in (EC, ME):
            x = vals(cells, (ts, role))
            print(f"  refresh {ts:>4}  {role:17s} n={len(x)}  M2 {mean(x):+.2f} +/- "
                  f"{t_crit(len(x) - 1) * math.sqrt(var(x) / len(x)):.2f}")
    t = contrast(cells, a.small)
    print(f"  gap EC - ME: refresh {NORMAL} {t['gap_normal']:+.2f}, refresh {a.small} {t['gap_small']:+.2f}")
    print(f"  D = {t['D']:+.3f} [95% CI {t['lo']:+.3f}, {t['hi']:+.3f}]  Welch-James F({t['df1']}, "
          f"{t['df2']:.1f}) = {t['F']:.2f}  p = {t['p']:.3g}  (exploratory follow-up)")


if __name__ == "__main__":
    main()
