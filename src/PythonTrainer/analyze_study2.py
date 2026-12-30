"""Study 2 analysis (plan sections 2-4). Run only after the data freeze (Check 6).

    python analyze_study2.py --dir runs/study2/main                  # full report
    python analyze_study2.py --dir runs/study2/main --core qtable,dqn128
                                                     # only under the PPO deadline rule (plan 7)
    python analyze_study2.py --dir runs/study2/pilot4 --seeds 900 --check-only
                                                                     # parsing check, prints no scores
    python analyze_study2.py --selftest              # formula check, false-alarm rate, synthetic data

Main measure M2 (final test vs the 4 unseen fighters). Core tests: H1 per core learner (Welch's
ANOVA over the 5 roles) and H2 (role x learner interaction, Welch-James), Holm over these tests.
Output: printed report + <dir>/analysis_study2_report.txt + <dir>/analysis_study2_tests.csv.
All scores are in hearts (health_diff x 10), except genomes (G1 attack_prob, G2 preferred_distance).
"""

import argparse
import csv
import glob
import io
import itertools
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
from contextlib import redirect_stdout

import numpy as np

from analyze import welch_ttest, _betai

TAG_RE = re.compile(r"^(qtable|dqn\d+c?|ppo\d+c?)_(.+)_s(\d+)_ep(\d+)$")
UNSEEN = ["defensive", "strafer", "beginner", "aggressive"]
EC, SU, ME, PA, RA, FC = "evolved_champion", "surpriser", "mentor", "pacer", "randomizer", "fixed_champion"
ROLES5 = [EC, SU, ME, PA, RA]          # the 5 compared roles; Fixed Champion is exploratory (E6)
GENOME_ROLES = [EC, SU, ME, PA]        # roles that export an evolved genome
SHORT = {EC: "EC", SU: "SU", ME: "ME", PA: "PA", RA: "RA", FC: "FC"}
LEARNERS = ["qtable", "dqn128", "ppo128", "dqn128c"]
CORE = ["qtable", "dqn128", "ppo128"]  # learners in the core tests (plan section 3)
CODE = {"qtable": "Q", "dqn128": "D", "ppo128": "P"}
MAIN = "M2"                            # main measure (plan section 2)
ALPHA = 0.05
CEILING = 9.0                          # hearts (E13)


# ------------------------------------------------------------------ stats helpers
def mean(x):
    return float(np.mean(x))


def var(x):
    return float(np.var(x, ddof=1)) if len(x) > 1 else float("nan")


def t_sf2(t, df):
    """two-sided p for |t| with df"""
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def t_crit(df, alpha=ALPHA):
    lo, hi = 0.0, 1000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if t_sf2(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def welch(a, b):
    """Welch test of mean(a) - mean(b): diff, 95% CI, t, df, p, Hedges' g."""
    a, b = [float(v) for v in a], [float(v) for v in b]
    if len(a) < 2 or len(b) < 2:
        return None
    t, df, p = welch_ttest(a, b)
    diff = mean(a) - mean(b)
    se = math.sqrt(var(a) / len(a) + var(b) / len(b))
    half = t_crit(df) * se
    na, nb = len(a), len(b)
    sp = math.sqrt(((na - 1) * var(a) + (nb - 1) * var(b)) / (na + nb - 2))
    g = diff / sp * (1 - 3 / (4 * (na + nb) - 9)) if sp > 0 else float("nan")
    return {"diff": diff, "lo": diff - half, "hi": diff + half, "t": t, "df": df, "p": p,
            "g": g, "na": na, "nb": nb, "ma": mean(a), "mb": mean(b)}


def diff_matrix(k):
    """(k-1) x k successive differences: rows e_i - e_(i+1)."""
    return np.eye(k)[:-1] - np.eye(k)[1:]


def f_sf(F, d1, d2):
    """P(F(d1, d2) > F)"""
    if not F > 0:
        return 1.0
    return _betai(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * F))


def welch_james(groups, C):
    """Welch-James test (Johansen 1980) of C mu = 0 with unequal group variances.
    One-way with C = diff_matrix(k) is Welch's ANOVA. Returns F, df1, df2, p."""
    n = np.array([len(g) for g in groups], float)
    if len(groups) < 2 or n.min() < 2:
        return None
    m = np.array([mean(g) for g in groups])
    s = np.array([var(g) for g in groups]) / n
    if s.min() <= 0:
        return None
    S = np.diag(s)
    C = np.asarray(C, float)
    q = C.shape[0]
    V = np.linalg.inv(C @ S @ C.T)
    cm = C @ m
    T = float(cm @ V @ cm)
    d = np.diag(S @ C.T @ V @ C)               # tr(S C' V C Q_j) for each group j
    A = float((d ** 2 / (n - 1)).sum())
    c = q + 2 * A - 6 * A / (q + 2)
    df2 = q * (q + 2) / (3 * A)
    F = T / c
    return {"F": F, "df1": q, "df2": df2, "p": f_sf(F, q, df2)}


def classic_f(groups, C):
    """Ordinary ANOVA F test of C mu = 0 with one pooled variance (equal-spread assumption; E15)."""
    n = np.array([len(g) for g in groups], float)
    if len(groups) < 2 or n.min() < 2:
        return None
    m = np.array([mean(g) for g in groups])
    df2 = float(n.sum() - len(groups))
    mse = sum((len(g) - 1) * var(g) for g in groups) / df2
    if mse <= 0:
        return None
    C = np.asarray(C, float)
    q = C.shape[0]
    cm = C @ m
    F = float(cm @ np.linalg.inv(C @ np.diag(1 / n) @ C.T) @ cm) / (q * mse)
    return {"F": F, "df1": q, "df2": df2, "p": f_sf(F, q, df2)}


def oneway(cells, l, meas, roles=ROLES5):
    """Welch's ANOVA across roles within learner l."""
    g = [vals(cells, l, r, meas) for r in roles]
    return welch_james(g, diff_matrix(len(roles))) if all(len(x) >= 2 for x in g) else None


def interaction(cells, ls, meas, roles=ROLES5):
    """Welch-James test of role x learner interaction (do the role differences change with the learner?)."""
    g = [vals(cells, l, r, meas) for l in ls for r in roles]
    if len(ls) < 2 or not all(len(x) >= 2 for x in g):
        return None
    return welch_james(g, np.kron(diff_matrix(len(ls)), diff_matrix(len(roles))))


def holm_adjust(pvals):
    """{id: Holm-adjusted p}; a test passes if its adjusted p < ALPHA (same as the step-down rule)."""
    order = sorted(pvals, key=pvals.get)
    m, out, run = len(order), {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (m - i) * pvals[k]))
        out[k] = run
    return out


def pearson(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4 or x.std() == 0 or y.std() == 0:
        return None
    r = float(np.corrcoef(x, y)[0, 1])
    df = len(x) - 2
    t = r * math.sqrt(df / max(1e-12, 1 - r * r))
    return r, t_sf2(t, df), len(x)


# ------------------------------------------------------------------ loading
def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fit_curve(hd):
    """S(t) = S_inf - (S_inf - S_0) exp(-t / tau), t in checkpoints (least squares; tau on a grid)."""
    y = np.asarray(hd, float)
    t = np.arange(1, len(y) + 1, dtype=float)
    taus = np.geomspace(0.25, 4 * len(y), 200)
    v = np.exp(-t[None, :] / taus[:, None])          # coefficient of S_0
    u = 1 - v                                         # coefficient of S_inf
    suu, svv, suv = (u * u).sum(1), (v * v).sum(1), (u * v).sum(1)
    suy, svy = u @ y, v @ y
    det = suu * svv - suv ** 2
    det = np.where(np.abs(det) < 1e-12, np.nan, det)
    s_inf = (svv * suy - suv * svy) / det
    s_0 = (suu * svy - suv * suy) / det
    sse = ((s_inf[:, None] * u + s_0[:, None] * v - y[None, :]) ** 2).sum(1)
    k = int(np.nanargmin(sse))
    return {"S_inf": float(s_inf[k]), "S_0": float(s_0[k]), "tau": float(taus[k])}


def load_runs(run_dir, seeds):
    """{(learner, role): {seed: record}} for finished runs with the given seeds."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "*_final_eval.csv"))):
        tag = os.path.basename(path)[:-len("_final_eval.csv")]
        m = TAG_RE.match(tag)
        if not m or int(m.group(3)) not in seeds:
            continue
        learner, role, seed, eps = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        base = os.path.join(run_dir, tag)
        met = read_csv(base + "_metrics.csv")
        hd = [10 * float(r["health_diff"]) for r in met]
        rec = {"tag": tag, "curve": hd, "M1": mean(hd),
               "M1w": 100 * mean([float(r["win_rate"]) for r in met]),
               "avg_td": mean([float(r["avg_td"]) for r in met]),
               "jitter": float(np.std(hd[-40:], ddof=1))}
        fe = {}
        for r in read_csv(path):              # budget window: fight-weighted mean of its snapshots
            b = int(r.get("budget") or r["snapshot_ep"])
            n = int(r.get("n_fights") or 1)
            fe.setdefault((b, r["fighter"]), []).append(
                (n, 10 * float(r["health_diff"]), 100 * float(r["win_rate"])))
        fw = {k: sum(n * w for n, _, w in v) / sum(n for n, _, _ in v) for k, v in fe.items()}
        fe = {k: sum(n * h for n, h, _ in v) / sum(n for n, _, _ in v) for k, v in fe.items()}
        for snap in sorted({s for s, _ in fe}):
            key = "" if snap == eps else f"_{snap // 1000}k"
            rec["M2" + key] = mean([fe[(snap, f)] for f in UNSEEN])
            rec["M2w" + key] = mean([fw[(snap, f)] for f in UNSEEN])
            rec["M3" + key] = fe[(snap, "wtap")]
            for f in ["wtap"] + UNSEEN:
                rec[f"F_{f}{key}"] = fe[(snap, f)]
        gpath = base + "_genome.json"
        if os.path.exists(gpath):
            with open(gpath, encoding="utf-8") as f:
                p = json.load(f)["params"]
            rec["G1"], rec["G2"] = float(p["attack_prob"]), float(p["preferred_distance"])
        tr = read_csv(base + "_train.csv") if os.path.exists(base + "_train.csv") else []
        if tr:
            rec["train_hd"] = 10 * mean([float(r["health_diff"]) for r in tr])
        gl = read_csv(base + "_genomes.csv") if os.path.exists(base + "_genomes.csv") else []
        for f in UNSEEN:
            if gl:
                rec[f"mindist_{f}"] = min(float(r[f"min_dist_{f}"]) for r in gl)
        cells.setdefault((learner, role), {})[seed] = rec
    return cells


def vals(cells, learner, role, measure, idx=None):
    runs = cells.get((learner, role), {})
    if idx is not None:                         # M1 over selected checkpoints (E16)
        return [mean([r["curve"][i] for i in idx]) for _, r in sorted(runs.items())]
    return [r[measure] for _, r in sorted(runs.items()) if measure in r]


# ------------------------------------------------------------------ report
def fmt_test(w, unit=""):
    return (f"diff {w['diff']:+.3f}{unit} [95% CI {w['lo']:+.3f}, {w['hi']:+.3f}]  "
            f"t({w['df']:.1f}) = {w['t']:+.2f}  p = {w['p']:.2g}  g = {w['g']:+.2f}  "
            f"(n {w['na']}/{w['nb']}; means {w['ma']:+.3f} / {w['mb']:+.3f})")


FIELDS = ["test", "family", "learner", "measure", "a", "b", "F", "df1", "df2", "diff", "lo", "hi",
          "t", "df", "p", "g", "p_holm", "holm_pass"]


def row(test, family, learner, measure, a="", b="", w=None, f=None, p_holm="", holm_pass=""):
    out = dict.fromkeys(FIELDS, "")
    out.update({"test": test, "family": family, "learner": learner, "measure": measure, "a": a, "b": b,
                "p_holm": p_holm, "holm_pass": holm_pass})
    if w:
        out.update({k: w[k] for k in ("diff", "lo", "hi", "t", "df", "p", "g")})
    if f:
        out.update({k: f[k] for k in ("F", "df1", "df2", "p")})
    return out


def fmt_f(r):
    return f"F({r['df1']}, {r['df2']:.1f}) = {r['F']:.2f}  p = {r['p']:.2g}"


def role_table(cells, l, meas, roles):
    """'EC +1.23 +/-0.45  SU ...': role means with 95% CI half-widths."""
    parts = []
    for r in roles:
        x = vals(cells, l, r, meas)
        if len(x) >= 2:
            parts.append(f"{SHORT[r]} {mean(x):+.2f} +/-{t_crit(len(x) - 1) * math.sqrt(var(x) / len(x)):.2f}")
        elif x:
            parts.append(f"{SHORT[r]} {mean(x):+.2f}")
    return "  ".join(parts)


def core_tests(cells, core, meas):
    """{id: (learners, result)}: H1 per core learner (5 roles), H2 role x learner interaction."""
    t = {f"H1-{CODE.get(l, l)}": ([l], oneway(cells, l, meas)) for l in core}
    t["H2"] = (list(core), interaction(cells, core, meas))
    return t


def ranking(cells, l, meas, out_rows):
    """10 role pairs, Welch t, Holm within the learner."""
    ws = {(a, b): welch(vals(cells, l, a, meas), vals(cells, l, b, meas))
          for a, b in itertools.combinations(ROLES5, 2)}
    ws = {k: w for k, w in ws.items() if w}
    adj = holm_adjust({k: w["p"] for k, w in ws.items()})
    order = sorted(ROLES5, key=lambda r: -mean(vals(cells, l, r, meas)))
    print(f"  {l}: order of means " + " > ".join(SHORT[r] for r in order) + f"  ({len(ws)} pairs)")
    for (a, b), w in ws.items():
        ok = adj[(a, b)] < ALPHA
        print(f"    {SHORT[a]} vs {SHORT[b]}: {fmt_test(w)}  Holm p = {adj[(a, b)]:.2g}{'  *' if ok else ''}")
        out_rows.append(row(f"rank {SHORT[a]}-{SHORT[b]}", "ranking", l, meas, a, b, w=w,
                            p_holm=adj[(a, b)], holm_pass=ok))


def report(cells, tourn, core, out_rows):
    pr = print
    learners = [l for l in LEARNERS if any(k[0] == l for k in cells)]
    learners += sorted({k[0] for k in cells} - set(learners))

    pr("=" * 100)
    pr("Runs per cell (seeds)")
    for l in learners:
        pr(f"  {l:8s} " + "  ".join(f"{SHORT[r]}={len(cells.get((l, r), {}))}"
                                    for r in [FC] + ROLES5 if (l, r) in cells))

    # ---------------- core
    pr("\n" + "=" * 100)
    pr(f"CORE TESTS on {MAIN} (final test vs the 4 unseen fighters, final snapshot window, hearts)")
    pr(f"  H1-x: Welch's ANOVA over the 5 roles within learner x.  H2: role x learner interaction "
       f"(Welch-James), learners {', '.join(core)}.  Holm over {len(core) + 1} tests, alpha {ALPHA}.")
    tests = core_tests(cells, core, MAIN)
    pv = {k: r["p"] for k, (_, r) in tests.items() if r}
    adj = holm_adjust(pv) if len(pv) == len(tests) else {}
    if not adj:
        pr(f"  Only {len(pv)} of {len(tests)} tests computable -> no Holm decision "
           f"(missing: {', '.join(k for k in tests if k not in pv)})")
    for k, (ls, r) in tests.items():
        if not r:
            pr(f"  {k}: not computable")
            continue
        ok = adj.get(k, 1.0) < ALPHA
        pr(f"  {k:5s} {'+'.join(ls):22s} {fmt_f(r)}"
           + (f"  Holm p = {adj[k]:.2g} -> {'PASS' if ok else 'fail'}" if adj else ""))
        out_rows.append(row(k, "core", "+".join(ls), MAIN, f=r, p_holm=adj.get(k, ""),
                            holm_pass=ok if adj else ""))
    pr(f"  Role means on {MAIN} (hearts, +/- 95% CI half-width):")
    for l in learners:
        pr(f"    {l:8s} " + role_table(cells, l, MAIN, ROLES5))
    ll = [l for l in core if all(vals(cells, l, r, MAIN) for r in ROLES5)]
    if len(ll) >= 2:
        pr("  H2 pattern: role mean minus the learner's mean over the 5 roles (hearts):")
        for l in ll:
            ms = [mean(vals(cells, l, r, MAIN)) for r in ROLES5]
            pr(f"    {l:8s} " + "  ".join(f"{SHORT[r]} {m - mean(ms):+.2f}" for r, m in zip(ROLES5, ms))
               + f"   top: {SHORT[ROLES5[int(np.argmax(ms))]]}")

    pr("\n" + "=" * 100)
    pr(f"RANKING on {MAIN}: 10 role pairs, Holm within the learner, alpha {ALPHA}; "
       "opened only if that learner's H1 passes")
    for l in core:
        if adj.get(f"H1-{CODE.get(l, l)}", 1.0) < ALPHA:
            ranking(cells, l, MAIN, out_rows)
        else:
            pr(f"  {l}: not opened ({'H1 did not pass' if adj else 'no Holm decision'})")

    # ---------------- secondary
    pr("\n" + "=" * 100)
    pr("SECONDARY: M1 (training average vs the Original fighter, set A), same tests, uncorrected p")
    for k, (ls, r) in core_tests(cells, core, "M1").items():
        if r:
            pr(f"  {k:5s} {'+'.join(ls):22s} {fmt_f(r)}")
            out_rows.append(row(k, "secondary", "+".join(ls), "M1", f=r))
    pr("  Role means on M1 (hearts):")
    for l in learners:
        pr(f"    {l:8s} " + role_table(cells, l, "M1", ROLES5))
    pr("  Win rates (%): M2w = unseen fighters, final window; M1w = training average vs the Original")
    for l in learners:
        for meas in ("M2w", "M1w"):
            pr(f"    {l:8s} {meas:4s} " + role_table(cells, l, meas, ROLES5))

    def ex(test, l, meas, a, b, note=""):
        w = welch(vals(cells, l, a, meas), vals(cells, l, b, meas))
        if w:
            pr(f"  {test} {l} {meas} {a} vs {b}: {fmt_test(w)} {note}")
            out_rows.append(row(test, "exploratory", l, meas, a, b, w=w))
        return w

    def ex_f(test, l, meas, roles=ROLES5):
        if not any(vals(cells, l, r, meas) for r in roles):
            return None
        r = oneway(cells, l, meas, roles)
        pr(f"  {test} {l:8s} {meas:9s} " + role_table(cells, l, meas, roles) + (f"   {fmt_f(r)}" if r else ""))
        if r:
            out_rows.append(row(test, "exploratory", l, meas, f=r))
        return r

    def ex_int(test, ls, meas, roles=ROLES5):
        r = interaction(cells, ls, meas, roles)
        if r:
            pr(f"  {test} role x learner ({'+'.join(ls)}) {meas}: {fmt_f(r)}")
            out_rows.append(row(test, "exploratory", "+".join(ls), meas, f=r))
        return r

    # ---------------- exploratory
    pr("\n" + "=" * 100)
    pr("EXPLORATORY (uncorrected p)")
    pr("E1 DQN-128c: sees the Q-table's 48 boxes, learns like DQN-128 (machine B; comparisons cross machines)")
    ex_f("E1", "dqn128c", MAIN)
    for other in ("qtable", "dqn128"):
        ex_int("E1", ["dqn128c", other], MAIN)
    pr("E2 shorter training: 10k and 25k snapshot windows")
    for l in learners:
        for key in ("_10k", "_25k"):
            ex_f("E2", l, MAIN + key)
    pr("E3 per fighter, final window (wtap = the Original = M3)")
    for l in learners:
        for f in ["wtap"] + UNSEEN:
            ex_f("E3", l, "F_" + f)
    pr("E4 within-learner tournament T1 (mean health lead vs learners of other roles)")
    for l, rows in tourn.items():
        t1 = {}
        for r in rows:
            hd = 10 * float(r["health_diff"])
            t1.setdefault((r["role_i"], r["tag_i"]), []).append(hd)
            t1.setdefault((r["role_j"], r["tag_j"]), []).append(-hd)
        for (role, tag), v in t1.items():
            m = TAG_RE.match(tag)
            if m and int(m.group(3)) in cells.get((l, role), {}):
                cells[(l, role)][int(m.group(3))]["T1"] = mean(v)
        ex_f("E4", l, "T1")
    pr("E5 cross-learner tournament: separate script, run after the main runs (plan section 4)")
    pr("E6 Fixed Champion vs Evolved Champion")
    for l in learners:
        for meas in (MAIN, "M1"):
            ex("E6", l, meas, FC, EC)
        ex("E6", l, "train_hd", FC, EC, "(learner's training-fight lead; lower = stronger opponent)")
    pr("E7 genomes of the evolving roles (G1 attack_prob, G2 preferred_distance)")
    for meas in ("G1", "G2"):
        for l in learners:
            ex_f("E7", l, meas, GENOME_ROLES)
        ex_int("E7", [l for l in learners if oneway(cells, l, meas, GENOME_ROLES)], meas, GENOME_ROLES)
    pr(f"E8 surprise as mechanism: run's average training TD error vs {MAIN}, within learner")
    for l in learners:
        x = [(r["avg_td"], r[MAIN]) for (ll_, role), runs in cells.items() if ll_ == l and role in ROLES5
             for r in runs.values() if MAIN in r]
        c = pearson(*zip(*x)) if len(x) >= 4 else None
        if c:
            pr(f"  {l:8s} r = {c[0]:+.2f}  p = {c[1]:.2g}  n = {c[2]}")
    pr(f"E9 training difficulty vs {MAIN} (quadratic y = a + b x + c x^2, x = learner's training-fight lead)")
    for l in learners:
        x = [(r["train_hd"], r[MAIN]) for (ll_, role), runs in cells.items() if ll_ == l and role in ROLES5
             for r in runs.values() if "train_hd" in r and MAIN in r]
        if len(x) >= 6:
            xs, ys = np.array(x).T
            X = np.column_stack([np.ones_like(xs), xs, xs ** 2])
            coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
            resid = ys - X @ coef
            s2 = float(resid @ resid) / (len(ys) - 3)
            se_c = math.sqrt(s2 * np.linalg.inv(X.T @ X)[2, 2])
            if coef[2] != 0:
                pr(f"  {l:8s} c = {coef[2]:+.4f} (SE {se_c:.4f}, t = {coef[2] / se_c:+.2f}; inverted U if c < 0), "
                   f"peak at x = {-coef[1] / (2 * coef[2]):+.2f}")
    pr("E10 stability: SD of the last 40 checkpoints (hearts), mean by role")
    for l in learners:
        pr(f"  {l:8s} " + "  ".join(f"{SHORT[r]} {mean(vals(cells, l, r, 'jitter')):.2f}"
                                    for r in [FC] + ROLES5 if vals(cells, l, r, "jitter")))
    pr("E11 leakage: closest training genome to a test fighter vs score against it (run x fighter)")
    for l in learners:
        x = [(r[f"mindist_{f}"], r[f"F_{f}"]) for (ll_, role), runs in cells.items()
             if ll_ == l and role in ROLES5 for r in runs.values() for f in UNSEEN if f"mindist_{f}" in r]
        c = pearson(*zip(*x)) if len(x) >= 4 else None
        if c:
            pr(f"  {l:8s} r = {c[0]:+.2f}  p = {c[1]:.2g}  n = {c[2]} (negative r = closer genome, higher score)")
    pr("E12 learning curves S(t) = S_inf - (S_inf - S_0) exp(-t/tau) on the set-A checkpoints "
       "(t in 250-episode steps); medians")
    for l in learners:
        for r in ROLES5:
            runs = cells.get((l, r), {})
            if not runs:
                continue
            fits = [fit_curve(x["curve"]) for x in runs.values()]
            for x, fcv in zip(runs.values(), fits):
                x["S_inf"], x["log_tau"] = fcv["S_inf"], math.log(fcv["tau"])
            pr(f"    {l:8s} {r:17s} S_inf {np.median([f['S_inf'] for f in fits]):+.2f}  "
               f"S_0 {np.median([f['S_0'] for f in fits]):+.2f}  tau {np.median([f['tau'] for f in fits]):.1f}")
        ex_f("E12", l, "S_inf")
        ex_f("E12", l, "log_tau")
    ll = [l for l in learners if all(vals(cells, l, r, MAIN) for r in ROLES5)]
    if ll:
        cm = np.array([[mean(vals(cells, l, r, MAIN)) for r in ROLES5] for l in ll])
        g = cm.mean()
        le, re_ = cm.mean(axis=1) - g, cm.mean(axis=0) - g
        pr(f"  {MAIN} cell means split into parts (unweighted, hearts): grand mean {g:+.2f}")
        pr("    learner: " + ", ".join(f"{l} {v:+.2f}" for l, v in zip(ll, le)))
        pr("    role:    " + ", ".join(f"{SHORT[r]} {v:+.2f}" for r, v in zip(ROLES5, re_)))
        for i, l in enumerate(ll):
            pr(f"    role x learner {l:8s} " + "  ".join(
                f"{SHORT[r]} {cm[i, j] - g - le[i] - re_[j]:+.2f}" for j, r in enumerate(ROLES5)))
    pr(f"E13 ceiling check: share of runs above {CEILING:.0f} hearts, {MAIN} / M1")
    for l in learners:
        pr(f"  {l:8s} " + "  ".join(
            f"{SHORT[r]} {np.mean([v > CEILING for v in vals(cells, l, r, MAIN)]):.0%}/"
            f"{np.mean([v > CEILING for v in vals(cells, l, r, 'M1')]):.0%}"
            for r in [FC] + ROLES5 if vals(cells, l, r, MAIN)))
    pr("E14 optional view-resolution sweep (plan section 9): separate script, not run here")
    pr(f"E15 sensitivity: core tests on {MAIN} with ordinary ANOVA (assumes equal spreads)")
    for l in core:
        g = [vals(cells, l, r, MAIN) for r in ROLES5]
        r = classic_f(g, diff_matrix(len(ROLES5))) if all(len(x) >= 2 for x in g) else None
        if r:
            pr(f"  H1-{CODE.get(l, l)} {l:8s} {fmt_f(r)}")
            out_rows.append(row("E15", "exploratory", l, MAIN, f=r))
    g = [vals(cells, l, r, MAIN) for l in core for r in ROLES5]
    if len(core) >= 2 and all(len(x) >= 2 for x in g):
        r = classic_f(g, np.kron(diff_matrix(len(core)), diff_matrix(len(ROLES5))))
        pr(f"  H2   {'+'.join(core)} {fmt_f(r)}")
        out_rows.append(row("E15", "exploratory", "+".join(core), MAIN, f=r))
    pr(f"E16 scale check: H2 on {MAIN} standardized within each learner "
       "(minus learner mean, divided by learner's pooled within-role SD)")
    if len(core) >= 2 and all(len(x) >= 2 for x in g):
        zg = []
        for l in core:
            gl = [np.asarray(vals(cells, l, r, MAIN), float) for r in ROLES5]
            mu = mean(np.concatenate(gl))
            sd = math.sqrt(sum((len(x) - 1) * var(x) for x in gl) / sum(len(x) - 1 for x in gl))
            zg += [list((x - mu) / sd) for x in gl]
        r = welch_james(zg, np.kron(diff_matrix(len(core)), diff_matrix(len(ROLES5))))
        if r:
            pr(f"  H2z  {'+'.join(core)} {fmt_f(r)}")
            out_rows.append(row("E16", "exploratory", "+".join(core), MAIN + "_z", f=r))


def check_only(cells, tourn, core):
    """Parsing check: counts and which tests are computable. Prints no scores."""
    print("Runs per cell:")
    for (l, r), runs in sorted(cells.items()):
        keys = sorted(set.intersection(*(set(x) for x in runs.values())))
        print(f"  {l:8s} {r:17s} n={len(runs)}  fields: {', '.join(k for k in keys if k not in ('tag', 'curve'))}")
    for l in core:
        n = [len(vals(cells, l, r, MAIN)) for r in ROLES5]
        print(f"  H1-{CODE.get(l, l)}: {MAIN} runs per role {n} -> "
              f"{'computable' if min(n) >= 2 else 'needs >= 2 seeds per cell'}")
    for l, rows in tourn.items():
        print(f"  tournament {l}: {len(rows)} rows")


# ------------------------------------------------------------------ self-test
def selftest():
    """(1) Welch-James one-way = Welch's ANOVA formula; (2) false-alarm rate with no effect and
    unequal variances; (3) synthetic runs with known effects are found by the core tests."""
    ok = True
    rng = np.random.default_rng(1)
    g = [rng.normal(m, s, n) for m, s, n in ((0, 1, 30), (0.5, 2, 25), (1, 0.5, 30), (0, 3, 28), (0.2, 1, 30))]
    k = len(g)
    n = np.array([len(x) for x in g], float)
    mm = np.array([x.mean() for x in g])
    w = n / np.array([x.var(ddof=1) for x in g])
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    F = (w * (mm - (w * mm).sum() / w.sum()) ** 2).sum() / (k - 1) / (1 + 2 * (k - 2) / (k * k - 1) * lam)
    df2 = (k * k - 1) / (3 * lam)
    r = welch_james(g, diff_matrix(k))
    same = abs(r["F"] - F) < 1e-9 * F and abs(r["df2"] - df2) < 1e-9 * df2
    ok &= same
    print(f"  (1) Welch-James one-way vs Welch's ANOVA formula: F {r['F']:.6f} / {F:.6f}, "
          f"df2 {r['df2']:.4f} / {df2:.4f} -> {'same' if same else 'DIFFERENT'}")
    gm = np.concatenate(g).mean()
    ssb = sum(len(x) * (x.mean() - gm) ** 2 for x in g)
    ssw = sum(((x - x.mean()) ** 2).sum() for x in g)
    F0 = (ssb / (k - 1)) / (ssw / (n.sum() - k))
    r0 = classic_f(g, diff_matrix(k))
    same0 = abs(r0["F"] - F0) < 1e-9 * F0
    ok &= same0
    print(f"  (1b) ordinary ANOVA (E15) vs textbook formula: F {r0['F']:.6f} / {F0:.6f} -> "
          f"{'same' if same0 else 'DIFFERENT'}")

    sims, sd_role, sd_learner = 3000, [1, 2, 0.5, 3, 1], [1, 3, 0.5]
    level, role_eff = [-2, 7, 8], [0, 1, -1, 0.5, 0]     # additive effects only: no interaction
    rej1 = rej2 = 0
    for _ in range(sims):
        rej1 += welch_james([rng.normal(0, s, 30) for s in sd_role], diff_matrix(5))["p"] < ALPHA
        g2 = [rng.normal(lv + re_, s * t, 30) for lv, t in zip(level, sd_learner)
              for re_, s in zip(role_eff, sd_role)]
        rej2 += welch_james(g2, np.kron(diff_matrix(3), diff_matrix(5)))["p"] < ALPHA
    for name, rej in (("one-way (H1)", rej1), ("interaction (H2)", rej2)):
        good = 0.035 <= rej / sims <= 0.065
        ok &= good
        print(f"  (2) false-alarm rate at {ALPHA}, {name}, no effect, unequal SDs: {rej / sims:.3f} "
              f"(want 0.035-0.065) -> {'ok' if good else 'BAD'}")

    tmp = tempfile.mkdtemp(prefix="s2_selftest_")
    rnd = random.Random(1)
    truth = {"qtable": {EC: -2.0, SU: -0.5, ME: 0.5, PA: -1.0, RA: -0.6, FC: -2.2},
             "dqn128": {EC: 7.0, SU: 5.0, ME: 6.0, PA: 6.0, RA: 6.0, FC: 7.0},
             "ppo128": {r: 8.0 for r in [FC] + ROLES5},
             "dqn128c": {r: 3.0 for r in [FC] + ROLES5}}
    gen = {SU: (0.55, 2.0), ME: (0.80, 2.6)}
    for l, roles in truth.items():
        for r, m in roles.items():
            for s in range(30):
                base = os.path.join(tmp, f"{l}_{r}_s{s}_ep50000")
                off = rnd.gauss(0, 1.0)
                with open(base + "_metrics.csv", "w") as f:
                    f.write("episode,avg_td,health_diff,hdiff_ema,hdiff_best,win_rate,dmg_ratio,avg_steps,"
                            "timeout_rate,mentor_b_hd\n")
                    for i in range(200):
                        hd = (m + off) * (1 - math.exp(-(i + 1) / 20)) + rnd.gauss(0, 1)
                        f.write(f"{(i + 1) * 250},{rnd.random():.3f},{hd / 10:.6f},0,0,{rnd.random():.3f},1,100,0,\n")
                with open(base + "_final_eval.csv", "w") as f:
                    f.write("budget,snapshot_ep,fighter,n_fights,health_diff,win_rate,dmg_ratio,avg_steps,"
                            "timeout_rate\n")
                    for b in (10000, 25000, 50000):
                        for snap in (b - 250, b):
                            for fi in ["wtap"] + UNSEEN:
                                f.write(f"{b},{snap},{fi},10,{(m + off + rnd.gauss(0, 1)) / 10:.6f},0.5,1,100,0\n")
                with open(base + "_train.csv", "w") as f:
                    f.write("episode,health_diff,abs_health_diff,win_rate,timeout_rate,total_damage,avg_steps,avg_td\n")
                    f.write(f"250,{(m + off) / 10:.6f},0.5,0.5,0.1,1.2,100,0.3\n")
                if r in GENOME_ROLES:
                    a, d = gen.get(r, (0.6, 2.2))
                    with open(base + "_genome.json", "w") as f:
                        json.dump({"params": {"attack_prob": a + rnd.gauss(0, 0.1),
                                              "preferred_distance": d + rnd.gauss(0, 0.3)}}, f)
    cells = load_runs(tmp, set(range(30)))
    rows = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(cells, {}, CORE, rows)
    shutil.rmtree(tmp, ignore_errors=True)
    got = {r["test"]: r for r in rows if r["family"] == "core"}
    for k, want in {"H1-Q": True, "H1-D": True, "H1-P": False, "H2": True}.items():
        r = got.get(k)
        good = r is not None and r["holm_pass"] is want
        ok &= good
        print(f"  (3) {k}: " + (f"F {r['F']:.2f} p {r['p']:.2g} Holm p {r['p_holm']:.2g} pass={r['holm_pass']} "
                             f"(want {want})" if r else "missing"))
    rank = {(r["learner"], r["test"]): r["holm_pass"] for r in rows if r["family"] == "ranking"}
    good = (rank.get(("qtable", "rank EC-ME")) is True and rank.get(("dqn128", "rank EC-SU")) is True
            and not any(l == "ppo128" for l, _ in rank) and len(rank) == 20)
    ok &= good
    print(f"  (3) ranking: {len(rank)} pairs (want 20, none for ppo128); EC-ME qtable and EC-SU dqn128 "
          f"pass -> {'ok' if good else 'BAD'}")
    text = buf.getvalue()
    missing = [m for m in [f"E{i} " for i in range(1, 17)] + ["RANKING", "SECONDARY"] if m not in text]
    ok &= not missing
    print(f"  report sections: {'all present' if not missing else 'missing ' + ', '.join(missing)}")
    print("SELFTEST " + ("PASS" if ok else "FAIL"))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/study2/main")
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--core", default=",".join(CORE),
                    help="learners in the core tests; qtable,dqn128 only under the PPO deadline rule (plan 7)")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    core = args.core.split(",")

    lo, _, hi = args.seeds.partition("-")
    cells = load_runs(args.dir, set(range(int(lo), int(hi or lo) + 1)))
    tourn = {}
    for path in glob.glob(os.path.join(args.dir, "tournament_*.csv")):
        tourn[os.path.basename(path)[len("tournament_"):-4]] = read_csv(path)
    if args.check_only:
        check_only(cells, tourn, core)
        return

    rows = []
    buf = io.StringIO()
    with redirect_stdout(buf):
        report(cells, tourn, core, rows)
    text = buf.getvalue()
    print(text)
    with open(os.path.join(args.dir, "analysis_study2_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(args.dir, "analysis_study2_tests.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
