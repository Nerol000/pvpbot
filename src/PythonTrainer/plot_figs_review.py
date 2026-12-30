"""Review drafts for the paper's Study 1 figures (plotting only; frozen data runs/study2/freeze_v1).
Writes to figs_revision/review/ and never overwrites the paper figures.

  fig_learning_curves_study1.png : top row = secondary measurement over training (health lead vs the
        Original, every 250 episodes; mean of 30 seeds, 2,000-episode moving average, 95% CI band);
        bottom row = main measurement at the 10k / 25k / 50k snapshot windows (mean +/- 95% CI).
  fig_study2_h1_samespan.png     : Figure 2 with every panel spanning the same number of hearts.
  fig_study2_h1_sharedaxis.png   : Figure 2 with one shared y-axis (for comparison only).
  fig_study2_H2_nolines.png      : Figure 3 as a dot plot (no lines between opponents).

    python plot_figs_review.py
"""

import csv
import glob
import os
import re

import numpy as np

from analyze_study2 import load_runs
from plot_study2_h1h2 import (COLOR, H1_TEST, LEARNERS, NAME, ROLES, SHORT, ci_half, fmt_p, letters,
                              read_tests, sig)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "runs", "study2", "freeze_v1")
OUT = os.path.join(HERE, "figs_revision", "review")
SMOOTH = 8                      # checkpoints = 2,000 episodes
CREDIT = "Figure drawn with Python/matplotlib; plotting code written with AI assistance (GitHub Copilot)."


def curves(data=DATA):
    out = {}
    for p in glob.glob(os.path.join(data, "*_metrics.csv")):
        m = re.match(r"(qtable|dqn128c|dqn128|ppo128)_(\w+?)_s(\d+)_ep50000_metrics\.csv$", os.path.basename(p))
        if not m or int(m.group(3)) > 29 or m.group(2) not in ROLES:
            continue
        with open(p) as f:
            y = [float(r["health_diff"]) * 10 for r in csv.DictReader(f)]
        out.setdefault((m.group(1), m.group(2)), []).append(y)
    return {k: np.array(v) for k, v in out.items()}


def stats_and_letters(cells, pairs):
    stats = {}
    for lk, *_ in LEARNERS:
        for r in ROLES:
            v = np.array([x["M2"] for _, x in sorted(cells[(lk, r)].items())])
            stats[(lk, r)] = {"vals": v, "mean": v.mean(), "ci": ci_half(v), "n": len(v)}
    let = {}
    for lk, *_ in LEARNERS:
        differ = {k: sig(v) for (l, k), v in pairs.items() if l == lk}
        let[lk] = letters({r: stats[(lk, r)]["mean"] for r in ROLES}, differ)
    return stats, let


def fig_curves(plt, cells):
    C = curves()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), gridspec_kw={"height_ratios": [1.35, 1]})
    k = np.ones(SMOOTH) / SMOOTH
    for col, (lk, lname, _, _) in enumerate(LEARNERS):
        ax = axes[0, col]
        for r in ROLES:
            A = C[(lk, r)]
            sm = np.array([np.convolve(a, k, mode="valid") for a in A])
            mu, h = sm.mean(0), np.array([ci_half(sm[:, i]) for i in range(sm.shape[1])])
            x = (np.arange(sm.shape[1]) + SMOOTH) * 250
            ax.plot(x, mu, color=COLOR[r], linewidth=1.6, label=NAME[r])
            ax.fill_between(x, mu - h, mu + h, color=COLOR[r], alpha=0.15, linewidth=0)
        ax.set_title(lname, fontsize=11)
        ax.set_ylim(-10, 10)
        ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 50000)
        ax.set_xticks([0, 10000, 20000, 30000, 40000, 50000], ["0", "10k", "20k", "30k", "40k", "50k"])
        ax.set_xlabel("training episodes (fights)")
        ax2 = axes[1, col]
        for j, r in enumerate(ROLES):
            ys, es = [], []
            for key in ("M2_10k", "M2_25k", "M2"):
                v = np.array([x[key] for _, x in sorted(cells[(lk, r)].items())])
                ys.append(v.mean())
                es.append(ci_half(v))
            xs = np.array([10000, 25000, 50000]) + (j - 2) * 700
            ax2.errorbar(xs, ys, yerr=es, color=COLOR[r], marker="o", markersize=5, capsize=3,
                         linewidth=1.4, markerfacecolor="white")
        ax2.set_xlim(5000, 55000)
        ax2.set_xticks([10000, 25000, 50000], ["10k", "25k", "50k"])
        ax2.set_xlabel("training length (snapshot window)")
        ax2.grid(True, axis="y", alpha=0.3)
    axes[0, 0].set_ylabel("secondary measurement during training:\nhealth lead vs the Original (hearts)")
    axes[1, 0].set_ylabel("main measurement:\nhealth lead vs 4 unseen fighters (hearts)")
    axes[0, 2].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Learning over training, Study 1 (30 seeds per opponent; lines/points = mean, shading/bars = "
                 "95% CI; top row smoothed over 2,000 episodes)", fontsize=10.5)
    fig.text(0.5, -0.01, "Top row: one shared axis (same test for every method). Bottom row: each method has "
             "its own axis. " + CREDIT, ha="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def fig_h1(plt, stats, let, core, mode):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=(mode == "shared"))
    ranges = {lk: (min(stats[(lk, r)]["vals"].min() for r in ROLES),
                   max(stats[(lk, r)]["vals"].max() for r in ROLES)) for lk, *_ in LEARNERS}
    span = max(hi - lo for lo, hi in ranges.values()) * 1.25
    glo, ghi = min(lo for lo, _ in ranges.values()), max(hi for _, hi in ranges.values())
    for ax, (lk, lname, _, _) in zip(axes, LEARNERS):
        lo, hi = ranges[lk]
        if mode == "shared":
            y0, y1 = glo - 0.6, ghi + 2.4
        else:
            mid = (lo + hi) / 2
            y0, y1 = mid - span / 2, mid + span / 2 + 0.15 * span
        for i, r in enumerate(ROLES):
            s = stats[(lk, r)]
            jit = np.random.default_rng(i).uniform(-0.17, 0.17, s["n"])
            ax.scatter(i + jit, s["vals"], s=14, color=COLOR[r], facecolors="white", linewidths=0.9, alpha=0.8)
            ax.errorbar(i, s["mean"], yerr=s["ci"], color="black", marker="o", markersize=5, capsize=4,
                        linewidth=1.6, zorder=5)
            ax.text(i, (hi if mode != "shared" else ghi) + 0.06 * (y1 - y0), let[lk][r], ha="center",
                    va="bottom", fontsize=11, fontweight="bold")
        t = core[H1_TEST[lk]]
        ax.set_title(f"{lname}\n{H1_TEST[lk]}: F({t['df1']}, {float(t['df2']):.1f}) = {float(t['F']):.1f}, "
                     f"Holm p {fmt_p(float(t['p_holm']))}", fontsize=10)
        ax.set_xticks(range(len(ROLES)), [SHORT[r] for r in ROLES])
        ax.set_ylim(y0, y1)
        ax.grid(True, axis="y", alpha=0.3)
        if y0 < 0 < y1:
            ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("main measurement: health lead vs 4 unseen fighters (hearts)")
    note = ("every panel spans the same number of hearts" if mode != "shared" else "one shared axis")
    fig.suptitle("H1: the training opponent's role changes the learner's final score (30 seeds per role; "
                 f"black = mean +/- 95% CI; same letter = not significantly different, Holm; {note})", fontsize=10)
    fig.text(0.5, -0.03, "EC Evolved Champion, SU Surpriser, ME Mentor, PA Pacer, RA Randomizer. " + CREDIT,
             ha="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def fig_h2(plt, stats, core):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(ROLES))
    for i in x[::2]:
        ax.axvspan(i - 0.5, i + 0.5, color="0.95", zorder=0)
    for j, (lk, lname, color, mk) in enumerate(LEARNERS):
        lm = np.mean([stats[(lk, r)]["mean"] for r in ROLES])
        y = np.array([stats[(lk, r)]["mean"] - lm for r in ROLES])
        e = np.array([stats[(lk, r)]["ci"] for r in ROLES])
        ax.errorbar(x + (j - 1) * 0.22, y, yerr=e, color=color, linestyle="none", marker=mk, markersize=8,
                    capsize=3, linewidth=1.8, markerfacecolor="white" if lk != "dqn128" else color,
                    label=f"{lname} (method mean {lm:+.2f})")
    ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xlim(-0.5, len(ROLES) - 0.5)
    ax.set_xticks(x, [NAME[r] for r in ROLES])
    ax.set_ylabel("main measurement minus the method's own mean\nover the 5 opponents (hearts)")
    t = core["H2"]
    ax.set_title(f"H2: the best opponent depends on the method\nopponent x method F({t['df1']}, "
                 f"{float(t['df2']):.1f}) = {float(t['F']):.1f}, Holm p {fmt_p(float(t['p_holm']))}", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right", title="mean +/- 95% CI", title_fontsize=8)
    fig.text(0.5, -0.02, CREDIT, ha="center", fontsize=8)
    fig.tight_layout()
    return fig


DATA_C = os.path.join(HERE, "runs", "study2", "imports", "dqn128c_2026-12-11", "results")
METHODS = LEARNERS + [("dqn128c", "DQN-128c (exploratory)", "0.45", "D")]


def fig_by_method(plt, cells, cells_c):
    """Average over the 5 opponents: one line per method (each seed's 5 runs averaged first)."""
    C = {**curves(), **curves(DATA_C)}
    k = np.ones(SMOOTH) / SMOOTH
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
    for j, (lk, lname, color, mk) in enumerate(METHODS):
        A = np.mean([C[(lk, r)] for r in ROLES], axis=0)          # seeds x checkpoints
        sm = np.array([np.convolve(a, k, mode="valid") for a in A])
        mu, h = sm.mean(0), np.array([ci_half(sm[:, i]) for i in range(sm.shape[1])])
        x = (np.arange(sm.shape[1]) + SMOOTH) * 250
        ls = "--" if lk == "dqn128c" else "-"
        a1.plot(x, mu, color=color, linewidth=1.8, linestyle=ls, label=lname)
        a1.fill_between(x, mu - h, mu + h, color=color, alpha=0.15, linewidth=0)
        src = cells_c if lk == "dqn128c" else cells
        ys, es = [], []
        for key in ("M2_10k", "M2_25k", "M2"):
            seeds = sorted(set.intersection(*[set(src[(lk, r)]) for r in ROLES]))
            v = np.array([np.mean([src[(lk, r)][s][key] for r in ROLES]) for s in seeds])
            ys.append(v.mean())
            es.append(ci_half(v))
        a2.errorbar(np.array([10000, 25000, 50000]) + (j - 1.5) * 700, ys, yerr=es, color=color, marker=mk,
                    markersize=6, capsize=3, linewidth=1.6, linestyle=ls, markerfacecolor="white", label=lname)
    a1.set_ylim(-10, 10)
    a1.set_xlim(0, 50000)
    a1.set_xticks([0, 10000, 20000, 30000, 40000, 50000], ["0", "10k", "20k", "30k", "40k", "50k"])
    a1.set_xlabel("training episodes (fights)")
    a1.set_ylabel("health lead vs the Original (hearts)")
    a1.set_title("(a) During training: vs the Original, every 250 episodes\n(smoothed over 2,000 episodes)",
                 fontsize=10)
    a2.set_xlim(5000, 55000)
    a2.set_xticks([10000, 25000, 50000], ["10k", "25k", "50k"])
    a2.set_xlabel("training length (snapshot window)")
    a2.set_ylabel("main measurement: health lead vs\n4 unseen fighters (hearts)")
    a2.set_title("(b) Main measurement after 10k / 25k / 50k episodes", fontsize=10)
    a2.set_ylim(-10, 10)
    for a in (a1, a2):
        a.axhline(0, color="0.5", linewidth=0.8, linestyle=":")
        a.grid(True, alpha=0.3)
    a1.legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Learning by method, averaged over the 5 training opponents (30 seeds; mean, 95% CI)", fontsize=11)
    fig.text(0.5, -0.03, "Both panels use the same vertical scale (-10 to +10 hearts). DQN-128c = DQN-128 that sees "
             "only the Q-table's 48 boxes (exploratory, other computer). " + CREDIT, ha="center", fontsize=8.5)
    fig.tight_layout()
    return fig


def fig_h2_tight(plt, stats, core):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(ROLES))
    for i in x[::2]:
        ax.axvspan(i - 0.5, i + 0.5, color="0.94", zorder=0)
    for j, (lk, lname, color, mk) in enumerate(LEARNERS):
        lm = np.mean([stats[(lk, r)]["mean"] for r in ROLES])
        y = np.array([stats[(lk, r)]["mean"] - lm for r in ROLES])
        e = np.array([stats[(lk, r)]["ci"] for r in ROLES])
        ax.errorbar(x + (j - 1) * 0.12, y, yerr=e, color=color, linestyle="none", marker=mk, markersize=7,
                    capsize=2.5, linewidth=1.6, markerfacecolor="white" if lk != "dqn128" else color,
                    label=f"{lname} (its mean over the 5 opponents = {lm:+.2f})")
    ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xlim(-0.5, len(ROLES) - 0.5)
    ax.set_xticks(x, [NAME[r] for r in ROLES])
    ax.set_ylabel("main measurement relative to the method's\nown average (hearts; 0 = that method's average)")
    t = core["H2"]
    ax.set_title(f"H2: the best opponent depends on the method\nopponent x method F({t['df1']}, "
                 f"{float(t['df2']):.1f}) = {float(t['F']):.1f}, Holm p {fmt_p(float(t['p_holm']))}", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", title="mean +/- 95% CI", title_fontsize=8)
    fig.text(0.5, -0.02, CREDIT, ha="center", fontsize=8)
    fig.tight_layout()
    return fig


def fig_h2_raw(plt, stats, core):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(ROLES))
    for i in x[::2]:
        ax.axvspan(i - 0.5, i + 0.5, color="0.94", zorder=0)
    for j, (lk, lname, color, mk) in enumerate(LEARNERS):
        y = np.array([stats[(lk, r)]["mean"] for r in ROLES])
        e = np.array([stats[(lk, r)]["ci"] for r in ROLES])
        ax.errorbar(x + (j - 1) * 0.12, y, yerr=e, color=color, linestyle="none", marker=mk, markersize=7,
                    capsize=2.5, linewidth=1.6, markerfacecolor="white" if lk != "dqn128" else color, label=lname)
    ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xlim(-0.5, len(ROLES) - 0.5)
    ax.set_xticks(x, [NAME[r] for r in ROLES])
    ax.set_ylabel("main measurement: health lead vs\n4 unseen fighters (hearts)")
    ax.set_title("H2 shown with raw scores (for comparison only)", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="center", bbox_to_anchor=(0.5, 0.6), ncol=3, title="mean +/- 95% CI", title_fontsize=8)
    fig.text(0.5, -0.02, CREDIT, ha="center", fontsize=8)
    fig.tight_layout()
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    cells = load_runs(DATA, set(range(30)))
    core, pairs = read_tests(os.path.join(DATA, "analysis_study2_tests.csv"))
    stats, let = stats_and_letters(cells, pairs)
    for name, fig in (("fig_learning_curves_study1.png", fig_curves(plt, cells)),
                      ("fig_study2_h1_samespan.png", fig_h1(plt, stats, let, core, "samespan")),
                      ("fig_study2_h1_sharedaxis.png", fig_h1(plt, stats, let, core, "shared")),
                      ("fig_study2_H2_nolines.png", fig_h2(plt, stats, core)),
                      ("fig_learning_by_method.png",
                       fig_by_method(plt, cells, load_runs(DATA_C, set(range(30))))),
                      ("fig_study2_H2_tight.png", fig_h2_tight(plt, stats, core)),
                      ("fig_study2_H2_raw.png", fig_h2_raw(plt, stats, core))):
        path = os.path.join(OUT, name)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Wrote", path)


if __name__ == "__main__":
    main()
