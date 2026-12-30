"""Export the paper's data for Study 1 (= project Study 2 data), using the paper's names.

    python export_paper_data.py
    -> runs/study2/paper_data/study1_per_run.csv     one row per training run (for Excel / own analysis)
    -> runs/study2/paper_data/study1_exploratory_dqn128c_per_run.csv   same columns, DQN-128c (exploratory)
    -> runs/study2/paper_data/study1_main_results.txt official results, to check one's own analysis
    -> runs/study2/paper_data/README.txt

Reads the frozen data (runs/study2/freeze_v1) read-only with analyze_study2.load_runs, so every
number equals the frozen analysis (the core tests are asserted). CSV columns (hearts = health lead x 10):
  learner, opponent, seed
  main_hearts        main measurement: final test, last 20 snapshots, avg over the 4 unseen fighters
  main_win_pct       win rate on the same fights
  secondary_hearts   secondary measurement: training average vs the Original fighter (200 checkpoints)
  secondary_win_pct  win rate on the same fights
  vs_original, vs_defensive, vs_strafer, vs_beginner, vs_aggressive   final test per fighter
"""
import csv
import math
import os

from analyze_study2 import (ROLES5, holm_adjust, interaction, load_runs, mean, oneway, read_csv,
                            t_crit, vals, var, welch)

SRC = os.path.join("runs", "study2", "freeze_v1")
DQN128C = os.path.join("runs", "study2", "imports", "dqn128c_2026-12-11", "results")
OUT = os.path.join("runs", "study2", "paper_data")
NAMES = {"evolved_champion": "Evolved Champion", "surpriser": "Surpriser", "mentor": "Mentor",
         "pacer": "Pacer", "randomizer": "Randomizer", "fixed_champion": "Fixed Champion"}
LEARNERS = {"qtable": "Q-table", "dqn128": "DQN-128", "ppo128": "PPO-128"}
MEAS = {"main": ("M2", "M2w"), "secondary": ("M1", "M1w")}   # internal analysis keys


def results_report(cells):
    """Plain-language official results (paper naming) for checking a student's own analysis.
    Asserts that every core test equals the frozen analysis (analysis_study2_tests.csv)."""
    frozen = {r["test"]: r for r in read_csv(os.path.join(SRC, "analysis_study2_tests.csv"))
              if r["family"] == "core"}
    L = ["STUDY 1 OFFICIAL RESULTS (frozen data; hearts = health lead x 10; n = 30 runs per group)",
         "Use this to CHECK your own analysis after you have done it yourself.", ""]
    for kind in ("main", "secondary"):
        key, wkey = MEAS[kind]
        L += ["=" * 100, f"{kind.upper()} MEASUREMENT", "=" * 100, "Group summary: mean +/- 95% CI half-width (SD), win rate"]
        for lk, lname in LEARNERS.items():
            L.append(f"  {lname}")
            for r in ROLES5:
                x = vals(cells, lk, r, key)
                w = mean(vals(cells, lk, r, wkey))
                h = t_crit(len(x) - 1) * math.sqrt(var(x) / len(x))
                L.append(f"    {NAMES[r]:17s} {mean(x):+.2f} +/- {h:.2f}  (SD {math.sqrt(var(x)):.2f})  win {w:.1f}%")
        tests = {f"H1{'abc'[i]} ({LEARNERS[lk]})": oneway(cells, lk, key) for i, lk in enumerate(LEARNERS)}
        tests["H2 opponent x learner"] = interaction(cells, list(LEARNERS), key)
        if kind == "main":
            holm = holm_adjust({k: t["p"] for k, t in tests.items()})
            ids = {"H1a (Q-table)": "H1-Q", "H1b (DQN-128)": "H1-D", "H1c (PPO-128)": "H1-P", "H2 opponent x learner": "H2"}
            for k, t in tests.items():
                fr = frozen[ids[k]]
                assert abs(t["F"] - float(fr["F"])) < 1e-9 and abs(holm[k] - float(fr["p_holm"])) < 1e-12, k
            L += ["", "MAIN RESULT - the 4 core tests (Welch's ANOVA for H1, Welch-James for H2; Holm over the 4 tests)"]
            for k, t in tests.items():
                L.append(f"  {k:24s} F({t['df1']}, {t['df2']:.1f}) = {t['F']:.2f}   p = {t['p']:.2g}   "
                         f"Holm p = {holm[k]:.2g}   {'PASS' if holm[k] < 0.05 else 'not significant'}")
        else:
            L += ["", "Same tests on the secondary measurement (not Holm-corrected)"]
            for k, t in tests.items():
                L.append(f"  {k:24s} F({t['df1']}, {t['df2']:.1f}) = {t['F']:.2f}   p = {t['p']:.2g}")
        if kind == "main":
            L += ["", "Pairs (Welch t-tests, Holm over the 10 pairs within each learner)"]
            for lk, lname in LEARNERS.items():
                pairs = {}
                for i, a in enumerate(ROLES5):
                    for b in ROLES5[i + 1:]:
                        pairs[(a, b)] = welch(vals(cells, lk, a, key), vals(cells, lk, b, key))
                adj = holm_adjust({k: w["p"] for k, w in pairs.items()})
                L.append(f"  {lname}")
                for (a, b), w in pairs.items():
                    L.append(f"    {NAMES[a]:17s} vs {NAMES[b]:17s} diff {w['diff']:+.2f} [{w['lo']:+.2f}, {w['hi']:+.2f}]"
                             f"  t({w['df']:.1f}) = {w['t']:+.2f}  p = {w['p']:.2g}  Holm p = {adj[(a, b)]:.2g}")
        L.append("")
    return "\n".join(L)


COLS = ["learner", "opponent", "seed", "main_hearts", "main_win_pct", "secondary_hearts",
        "secondary_win_pct", "vs_original", "vs_defensive", "vs_strafer", "vs_beginner", "vs_aggressive"]


def write_runs(cells, path, label):
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for (learner, role), runs in sorted(cells.items()):
            for seed, r in sorted(runs.items()):
                w.writerow([label[learner], NAMES[role], seed, f"{r['M2']:.4f}", f"{r['M2w']:.2f}",
                            f"{r['M1']:.4f}", f"{r['M1w']:.2f}", f"{r['F_wtap']:.4f}",
                            f"{r['F_defensive']:.4f}", f"{r['F_strafer']:.4f}",
                            f"{r['F_beginner']:.4f}", f"{r['F_aggressive']:.4f}"])
                n += 1
    return n


def dqn128c_report(cells):
    """Exploratory check values for DQN-128c (the DQN that sees only the Q-table's 48 boxes)."""
    L = ["=" * 100, "EXPLORATORY: DQN-128c (DQN-128 that sees only the Q-table's 48 boxes; trained on a different "
         "computer; not one of the core tests, no Holm correction)", "=" * 100,
         "Main measurement: mean +/- 95% CI half-width, win rate"]
    for r in ROLES5:
        x = vals(cells, "dqn128c", r, "M2")
        h = t_crit(len(x) - 1) * math.sqrt(var(x) / len(x))
        L.append(f"    {NAMES[r]:17s} {mean(x):+.2f} +/- {h:.2f}  win {mean(vals(cells, 'dqn128c', r, 'M2w')):.1f}%")
    t = oneway(cells, "dqn128c", "M2")
    L.append(f"  Average over the 5 opponents: {mean([mean(vals(cells, 'dqn128c', r, 'M2')) for r in ROLES5]):+.2f}")
    L.append(f"  Welch's ANOVA over the 5 opponents: F({t['df1']}, {t['df2']:.1f}) = {t['F']:.2f}, p = {t['p']:.2g}")
    return "\n".join(L) + "\n"


def main():
    cells = load_runs(SRC, set(range(30)))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "study1_per_run.csv")
    n = write_runs(cells, path, LEARNERS)
    dq = load_runs(DQN128C, set(range(30)))
    assert sum(len(v) for v in dq.values()) == 180
    n_dq = write_runs(dq, os.path.join(OUT, "study1_exploratory_dqn128c_per_run.csv"), {"dqn128c": "DQN-128c"})
    with open(os.path.join(OUT, "README.txt"), "w", encoding="utf-8") as f:
        f.write(__doc__)
    with open(os.path.join(OUT, "study1_main_results.txt"), "w", encoding="utf-8") as f:
        f.write(results_report(cells) + "\n" + dqn128c_report(dq))
    print(f"Wrote {n} runs to {path}, {n_dq} DQN-128c runs, and study1_main_results.txt "
          "(core tests match the frozen analysis)")


if __name__ == "__main__":
    main()
