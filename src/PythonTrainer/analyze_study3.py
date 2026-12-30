"""Study 3 (memory test) analysis, study3_memory_plan.md. Reuses Study 2's statistics.

    python analyze_study3.py --pilot                                   # pilot rule (plan 6)
    python analyze_study3.py --dir runs/study3/main --small 5000 --check-only   # no scores by group
    python analyze_study3.py --dir runs/study3/freeze_v1 --small 5000            # full report

H3: D = [EC - ME](normal memory) - [EC - ME](small memory) on M2, Welch-James contrast
[+1, -1, -1, +1], alpha 0.05 (single test). Output: printed report + <dir>/analysis_study3_report.txt.
"""

import argparse
import glob
import io
import json
import math
import os
import re
from contextlib import redirect_stdout

import numpy as np

from analyze_study2 import (load_runs, mean, read_csv, t_crit, var, welch, welch_james,
                            fmt_test)

NORMAL = 100000
EC, ME = "evolved_champion", "mentor"
TAG_RE = re.compile(r"^dqn128_b(\d+)_(.+)_s(\d+)_ep(\d+)$")


def groups(run_dir, seeds, sizes):
    """{(buffer, opponent): {seed: record}} from Study 2's loader (role = 'b<buffer>_<opponent>')."""
    out = {}
    for (learner, role), runs in load_runs(run_dir, seeds).items():
        m = re.match(r"^b(\d+)_(.+)$", role)
        if learner != "dqn128" or not m or int(m.group(1)) not in sizes:
            continue
        out[(int(m.group(1)), m.group(2))] = runs
    return out


def vals(cells, key, measure):
    return [r[measure] for _, r in sorted(cells.get(key, {}).items()) if measure in r]


def contrast(cells, small, measure):
    """D = [EC-ME](normal) - [EC-ME](small): Welch-James test + Welch-Satterthwaite 95% CI."""
    keys = [(NORMAL, EC), (NORMAL, ME), (small, EC), (small, ME)]
    g = [vals(cells, k, measure) for k in keys]
    if not all(len(x) >= 2 for x in g):
        return None
    wj = welch_james(g, np.array([[1.0, -1.0, -1.0, 1.0]]))
    v = [var(x) / len(x) for x in g]
    d = mean(g[0]) - mean(g[1]) - mean(g[2]) + mean(g[3])
    se = math.sqrt(sum(v))
    df = sum(v) ** 2 / sum(vi ** 2 / (len(x) - 1) for vi, x in zip(v, g))
    h = t_crit(df) * se
    return {"D": d, "lo": d - h, "hi": d + h, "se": se, "df_ci": df, **wj,
            "gap_normal": mean(g[0]) - mean(g[1]), "gap_small": mean(g[2]) - mean(g[3]),
            "n": [len(x) for x in g]}


def ci(x):
    return mean(x), t_crit(len(x) - 1) * math.sqrt(var(x) / len(x))


# ------------------------------------------------------------------ pilot (plan 6)
def pilot(run_dir):
    print("Pilot (plan section 6): P = mean health lead (hearts) vs the Original, checkpoints "
          "5,000-10,000, mean over seeds")
    P = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "dqn128_b*_randomizer_s*_metrics.csv"))):
        m = TAG_RE.match(os.path.basename(path)[:-len("_metrics.csv")])
        rows = [r for r in read_csv(path) if 5000 <= int(r["episode"]) <= 10000]
        P.setdefault(int(m.group(1)), {})[int(m.group(3))] = mean([10 * float(r["health_diff"]) for r in rows])
    for b in sorted(P, reverse=True):
        print(f"  buffer {b:>7d}: P = {mean(list(P[b].values())):+.2f}  (seeds "
              + ", ".join(f"{s}: {v:+.2f}" for s, v in sorted(P[b].items())) + ")")
    if NORMAL not in P or not mean(list(P[NORMAL].values())) > 0:
        print("RULE: 100,000 pilot P is not > 0 -> stop, revise the design (plan 6)")
        return None
    ref = mean(list(P[NORMAL].values()))
    ok = [b for b in P if b != NORMAL and mean(list(P[b].values())) > 0
          and mean(list(P[b].values())) >= 0.5 * ref]
    if not ok:
        print("RULE: no candidate qualifies -> stop, revise the design (plan 6)")
        return None
    print(f"RULE: smallest candidate with P > 0 and P >= half of {ref:+.2f} -> small memory = {min(ok)}")
    return min(ok)


# ------------------------------------------------------------------ checks (plan 4)
def check(run_dir, seeds, sizes):
    print("Integrity check (no scores by group)")
    bad = 0
    for b in sizes:
        for opp in (EC, ME):
            done = [s for s in seeds if os.path.exists(os.path.join(
                run_dir, f"dqn128_b{b}_{opp}_s{s}_ep50000_final_eval.csv"))]
            print(f"  b{b:<7d} {opp:17s} {len(done)}/{len(seeds)} complete")
    for path in glob.glob(os.path.join(run_dir, "*_study3_info.json")):
        with open(path, encoding="utf-8") as f:
            info = json.load(f)
        if info["buffer_capacity"] != info["buffer"] or info["max_transitions_held"] > info["buffer"]:
            bad += 1
            print(f"  MANIPULATION CHECK FAILED: {info['tag']}")
    codes = {json.load(open(p, encoding="utf-8"))["train_study3_sha256"]
             for p in glob.glob(os.path.join(run_dir, "*_study3_info.json"))}
    print(f"  manipulation check: {'all pass' if not bad else f'{bad} failed'}; "
          f"train_study3.py versions: {sorted(codes)}")


# ------------------------------------------------------------------ report
def report(cells, small, trend=()):
    print(f"Study 3 memory test: DQN-128, normal memory {NORMAL:,} vs small {small:,} transitions")
    short = {EC: "EC", ME: "ME"}
    print("Runs per group: " + "  ".join(f"b{b} {short[o]}={len(cells.get((b, o), {}))}"
                                          for b in (NORMAL, small) for o in (EC, ME)))
    print("\n" + "=" * 90 + "\nH3 on M2 (final test vs the 4 unseen fighters, hearts)")
    for b in (NORMAL, small):
        for o in (EC, ME):
            m, h = ci(vals(cells, (b, o), "M2"))
            w = mean(vals(cells, (b, o), "M2w"))
            print(f"  memory {b:>7,}  {o:17s} M2 {m:+.2f} +/-{h:.2f}  (win {w:.1f}%)")
    c = contrast(cells, small, "M2")
    print(f"  gap EC - ME: normal {c['gap_normal']:+.2f}, small {c['gap_small']:+.2f} hearts")
    print(f"  D = gap(normal) - gap(small) = {c['D']:+.3f} [95% CI {c['lo']:+.3f}, {c['hi']:+.3f}]  "
          f"Welch-James F({c['df1']}, {c['df2']:.1f}) = {c['F']:.2f}  p = {c['p']:.2g}")
    verdict = ("SUPPORTED" if c["p"] < 0.05 and c["D"] > 0 else
               "CONTRADICTED" if c["p"] < 0.05 else "NOT SUPPORTED (no change shown)")
    print(f"  H3: {verdict}")

    print("\n" + "=" * 90 + "\nEXPLORATORY (uncorrected)")
    print("E3-1 the H3 contrast on other measures")
    for meas in ["M1", "M2_10k", "M2_25k", "F_defensive", "F_strafer", "F_beginner", "F_aggressive"]:
        r = contrast(cells, small, meas)
        if r:
            print(f"  {meas:13s} gap normal {r['gap_normal']:+.2f}  small {r['gap_small']:+.2f}  "
                  f"D {r['D']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]  p = {r['p']:.2g}")
    print("E3-2 main effect of memory on M2 (both opponents pooled)")
    w = welch(vals(cells, (NORMAL, EC), "M2") + vals(cells, (NORMAL, ME), "M2"),
              vals(cells, (small, EC), "M2") + vals(cells, (small, ME), "M2"))
    print(f"  normal - small: {fmt_test(w)}")
    print("E3-3 simple effects: EC vs ME within each memory size (M2)")
    for b in (NORMAL, small):
        print(f"  memory {b:>7,}: {fmt_test(welch(vals(cells, (b, EC), 'M2'), vals(cells, (b, ME), 'M2')))}")
    print("E3-4 training difficulty (learner's training-fight lead, hearts)")
    for b in (NORMAL, small):
        for o in (EC, ME):
            m, h = ci(vals(cells, (b, o), "train_hd"))
            print(f"  memory {b:>7,}  {o:17s} {m:+.2f} +/-{h:.2f}")
    print("E3-5 reproducibility vs Study 2 DQN-128 (seeds 0-29), descriptive")
    s2 = os.path.join("runs", "study2", "freeze_v1")
    if os.path.isdir(s2):
        old = load_runs(s2, set(range(30)))
        for o in (EC, ME):
            a = [r["M2"] for r in old.get(("dqn128", o), {}).values()]
            m, h = ci(vals(cells, (NORMAL, o), "M2"))
            print(f"  {o:17s} Study 3 normal memory {m:+.2f} +/-{h:.2f}   Study 2 {mean(a):+.2f}")
    if trend:
        print("E3-6 trend over memory sizes (M2, hearts)")
        for b in [NORMAL, small, *trend]:
            ec, me = vals(cells, (b, EC), "M2"), vals(cells, (b, ME), "M2")
            if len(ec) < 2 or len(me) < 2:
                continue
            w = welch(ec, me)
            allv = ec + me
            low = sum(v < -3.0 for v in allv)
            print(f"  memory {b:>7,}: gap EC - ME {w['diff']:+.2f} [{w['lo']:+.2f}, {w['hi']:+.2f}]  "
                  f"SD of M2 {math.sqrt(var(allv)):.2f}  runs with M2 < -3 hearts: {low}/{len(allv)}")
        for b in trend:
            r = contrast(cells, b, "M2")
            if r:
                print(f"  normal vs {b:,}: D {r['D']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}]  "
                      f"F({r['df1']}, {r['df2']:.1f}) = {r['F']:.2f}  p = {r['p']:.2g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("runs", "study3", "main"))
    ap.add_argument("--small", type=int, default=5000, help="small memory size used for H3")
    ap.add_argument("--trend", default="2000", help="extra memory sizes for E3-6 (comma list)")
    ap.add_argument("--seeds", default="30-89")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    if args.pilot:
        pilot(os.path.join("runs", "study3", "pilot") if args.dir.endswith("main") else args.dir)
        return
    trend = [int(x) for x in args.trend.split(",") if x.strip()]
    sizes = [NORMAL, args.small, *trend]
    lo, _, hi = args.seeds.partition("-")
    seeds = list(range(int(lo), int(hi or lo) + 1))
    if args.check_only:
        check(args.dir, seeds, sizes)
        return
    cells = groups(args.dir, set(seeds), set(sizes))
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(cells, args.small, trend)
    text = buf.getvalue()
    print(text)
    with open(os.path.join(args.dir, "analysis_study3_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
