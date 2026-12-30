"""Export the paper's data for Study 2 (= project Study 3 data, the memory test), using the paper's names.

    python export_study3_paper_data.py
    -> runs/study3/paper_data/study2_per_run.csv       one row per training run (for Excel / own analysis)
    -> runs/study3/paper_data/study2_main_results.txt  official results, to check one's own analysis
    -> runs/study3/paper_data/README.txt

Reads the frozen data (runs/study3/freeze_v1) read-only with analyze_study3's loader and contrast, so
every number equals the frozen analysis (the H3 test is asserted against a fresh computation).
"""

import csv
import math
import os

from analyze_study3 import groups, contrast, vals, ci, NORMAL, EC, ME
from analyze_study2 import mean, var

FREEZE = os.path.join("runs", "study3", "freeze_v1")
OUT = os.path.join("runs", "study3", "paper_data")
SIZES = (100000, 5000, 2000)
SEEDS = set(range(30, 90))
NAMES = {EC: "Evolved Champion", ME: "Mentor"}
COLS = ["memory", "opponent", "seed", "main_hearts", "main_win_pct", "secondary_hearts", "secondary_win_pct",
        "vs_original", "vs_defensive", "vs_strafer", "vs_beginner", "vs_aggressive",
        "main_hearts_10k", "main_hearts_25k"]
README = """Study 2 (memory test) data for the paper (= project files 'study3'), exported from the frozen data
runs/study3/freeze_v1 (manifest runs/study3/freeze_v1_manifest.txt) by export_study3_paper_data.py.

study2_per_run.csv: one row per training run, 360 rows (3 memory sizes x 2 opponents x 60 seeds 30-89).
Columns (hearts = health lead x 10):
  memory             replay memory size in moves: 100000 (normal), 5000 (H3 test), 2000 (exploratory trend)
  opponent, seed     which run
  main_hearts        main measurement: final test, last 20 snapshots (50k), avg over the 4 unseen fighters
  main_win_pct       win rate on the same fights
  secondary_hearts   secondary measurement: training average vs the Original fighter (200 checkpoints)
  secondary_win_pct  win rate on the same fights
  vs_original ... vs_aggressive   final test (50k) per fighter
  main_hearts_10k / main_hearts_25k   main measurement at the 10k / 25k snapshot windows (exploratory only)

The H3 test uses main_hearts of memory 100000 and 5000 only. study2_main_results.txt has the official numbers
to check your own analysis against.
"""


def write_runs(cells, path):
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for b in SIZES:
            for role in (EC, ME):
                for seed, r in sorted(cells[(b, role)].items()):
                    w.writerow([b, NAMES[role], seed, f"{r['M2']:.4f}", f"{r['M2w']:.2f}", f"{r['M1']:.4f}",
                                f"{r['M1w']:.2f}", f"{r['F_wtap']:.4f}", f"{r['F_defensive']:.4f}",
                                f"{r['F_strafer']:.4f}", f"{r['F_beginner']:.4f}", f"{r['F_aggressive']:.4f}",
                                f"{r['M2_10k']:.4f}", f"{r['M2_25k']:.4f}"])
                    n += 1
    return n


def results(cells):
    L = ["STUDY 2 (memory test) - official results from the frozen data (runs/study3/freeze_v1)",
         "Main measurement in hearts; mean +/- 95% CI half-width; n = 60 runs per group.", "",
         "Group summary (main measurement)"]
    for b in SIZES:
        for role in (EC, ME):
            x = vals(cells, (b, role), "M2")
            m, h = ci(x)
            L.append(f"  memory {b:>7,}  {NAMES[role]:17s} {m:+.2f} +/- {h:.2f}  (SD {math.sqrt(var(x)):.2f})  "
                     f"win {mean(vals(cells, (b, role), 'M2w')):.1f}%")
    t = contrast(cells, 5000, "M2")
    verdict = ("SUPPORTED" if t["p"] < 0.05 and t["D"] > 0 else
               "CONTRADICTED" if t["p"] < 0.05 else "NOT SUPPORTED (no change shown)")
    L += ["", "MAIN RESULT - H3 (single planned test, alpha 0.05)",
          f"  gap Evolved Champion - Mentor: memory 100,000 {t['gap_normal']:+.2f}, memory 5,000 {t['gap_small']:+.2f}",
          f"  D = gap(100,000) - gap(5,000) = {t['D']:+.3f}  95% CI [{t['lo']:+.3f}, {t['hi']:+.3f}]",
          f"  Welch-James F({t['df1']}, {t['df2']:.1f}) = {t['F']:.3f}   p = {t['p']:.3g}   (= t^2, t = D / SE, SE = {t['se']:.3f})",
          f"  Verdict: {verdict}", "", "EXPLORATORY (uncorrected; never used to decide H3)"]
    t2 = contrast(cells, 2000, "M2")
    L.append(f"  Trend: gap at memory 2,000 {t2['gap_small']:+.2f}; D(100,000 vs 2,000) = {t2['D']:+.3f} "
             f"[{t2['lo']:+.3f}, {t2['hi']:+.3f}], p = {t2['p']:.3g}")
    for key, label in (("M2_10k", "10k window"), ("M2_25k", "25k window"), ("M1", "secondary measurement")):
        c = contrast(cells, 5000, key)
        L.append(f"  H3-type contrast on the {label}: D = {c['D']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}], p = {c['p']:.3g}")
    return "\n".join(L) + "\n", t


def main():
    cells = groups(FREEZE, SEEDS, set(SIZES))
    assert all(len(cells[(b, r)]) == 60 for b in SIZES for r in (EC, ME)), "expected 60 runs per group"
    os.makedirs(OUT, exist_ok=True)
    n = write_runs(cells, os.path.join(OUT, "study2_per_run.csv"))
    text, t = results(cells)
    assert abs(t["D"] - 0.044) < 0.001 and abs(t["p"] - 0.86) < 0.01, "H3 differs from the frozen report"
    with open(os.path.join(OUT, "study2_main_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as fh:
        fh.write(README)
    print(f"wrote {n} runs to {OUT}")
    print(text)


if __name__ == "__main__":
    main()
