"""Look-only drafts of Study 2 (project 'study3', memory test) figures from the frozen data.
Writes to figs_revision/review/ and never overwrites paper figures.

  fig_study3_gap.png      : (a) main measurement for each of the 6 groups (1 dot = 1 run, mean +/- 95% CI);
                            (b) the Evolved Champion - Mentor gap at each memory size (95% CI), H3 result.
  fig_study3_curves.png   : learning over training vs the Original, one line per memory size, per opponent.
  fig_study3_windows.png  : the EC - ME gap at the 10k / 25k / 50k windows per memory size (exploratory).

    python plot_study3_review.py
"""

import csv
import glob
import os
import re

import numpy as np

from analyze_study2 import t_crit
from analyze_study3 import contrast, groups

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "runs", "study3", "freeze_v1")
OUT = os.path.join(HERE, "figs_revision", "review")
SIZES = [100000, 5000, 2000]
LABEL = {100000: "100,000\n(normal)", 5000: "5,000\n(H3 test)", 2000: "2,000\n(exploratory)"}
OPP = {"evolved_champion": ("Evolved Champion", "#0072B2", "o"), "mentor": ("Mentor", "#D55E00", "s")}
MEMC = {100000: "#000000", 5000: "#E69F00", 2000: "#CC79A7"}
CREDIT = "Figure drawn with Python/matplotlib; plotting code written with AI assistance (GitHub Copilot)."


def ci(x):
    x = np.asarray(x, float)
    return x.mean(), t_crit(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def gap_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return a.mean() - b.mean(), t_crit(df) * np.sqrt(va + vb)


def vals(cells, b, opp, key="M2"):
    return [r[key] for _, r in sorted(cells[(b, opp)].items())]


def fig_gap(plt, cells):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    for i, b in enumerate(SIZES):
        for j, (opp, (name, color, mk)) in enumerate(OPP.items()):
            v = np.array(vals(cells, b, opp))
            x = i + (j - 0.5) * 0.36
            jit = np.random.default_rng(10 * i + j).uniform(-0.1, 0.1, len(v))
            a1.scatter(x + jit, v, s=12, color=color, facecolors="white", linewidths=0.8, alpha=0.7)
            m, h = ci(v)
            a1.errorbar(x, m, yerr=h, color="black", marker=mk, markersize=6, capsize=4, linewidth=1.6, zorder=5,
                        label=name if i == 0 else None, markerfacecolor=color)
    a1.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    a1.set_xticks(range(3), [LABEL[b] for b in SIZES])
    a1.set_xlabel("replay memory size (moves)")
    a1.set_ylabel("main measurement: health lead vs\n4 unseen fighters (hearts)")
    a1.set_title("(a) Each group (1 dot = 1 run, 60 per group; black = mean +/- 95% CI)", fontsize=10)
    a1.grid(True, axis="y", alpha=0.3)
    a1.legend(fontsize=8.5, loc="upper right")
    for i, b in enumerate(SIZES):
        g, h = gap_ci(vals(cells, b, "evolved_champion"), vals(cells, b, "mentor"))
        a2.errorbar(i, g, yerr=h, color="black", marker="o", markersize=8, capsize=5, linewidth=1.8,
                    markerfacecolor="white" if b == 2000 else "black")
        a2.text(i + 0.08, g, f"{g:+.2f}", va="center", fontsize=9)
    a2.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    a2.set_xticks(range(3), [LABEL[b] for b in SIZES])
    a2.set_xlim(-0.5, 2.6)
    a2.set_ylim(-0.3, 2.2)
    a2.set_xlabel("replay memory size (moves)")
    a2.set_ylabel("gap: Evolved Champion - Mentor (hearts)")
    t = contrast(cells, 5000, "M2")
    a2.set_title(f"(b) H3: D = gap(100,000) - gap(5,000) = {t['D']:+.2f}\n[95% CI {t['lo']:+.2f}, {t['hi']:+.2f}], "
                 f"p = {t['p']:.2f} -> not supported (hollow = exploratory)", fontsize=10)
    a2.grid(True, axis="y", alpha=0.3)
    fig.text(0.5, -0.03, CREDIT, ha="center", fontsize=8)
    fig.tight_layout()
    return fig


def curves():
    out = {}
    for p in glob.glob(os.path.join(DATA, "*_metrics.csv")):
        m = re.match(r"dqn128_b(\d+)_(evolved_champion|mentor)_s(\d+)_ep50000_metrics\.csv$", os.path.basename(p))
        with open(p) as f:
            out.setdefault((int(m.group(1)), m.group(2)), []).append(
                [float(r["health_diff"]) * 10 for r in csv.DictReader(f)])
    return {k: np.array(v) for k, v in out.items()}


def fig_curves(plt):
    C = curves()
    k = np.ones(8) / 8
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, (opp, (name, _, _)) in zip(axes, OPP.items()):
        for b in SIZES:
            sm = np.array([np.convolve(a, k, mode="valid") for a in C[(b, opp)]])
            mu = sm.mean(0)
            h = np.array([ci(sm[:, i])[1] for i in range(sm.shape[1])])
            x = (np.arange(sm.shape[1]) + 8) * 250
            ax.plot(x, mu, color=MEMC[b], linewidth=1.8, linestyle="--" if b == 2000 else "-",
                    label=f"memory {b:,}")
            ax.fill_between(x, mu - h, mu + h, color=MEMC[b], alpha=0.15, linewidth=0)
        ax.set_title(f"trained against {name}", fontsize=10)
        ax.set_xlim(0, 50000)
        ax.set_xticks([0, 10000, 20000, 30000, 40000, 50000], ["0", "10k", "20k", "30k", "40k", "50k"])
        ax.set_xlabel("training episodes (fights)")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylim(0, 10)
    axes[0].set_ylabel("health lead vs the Original (hearts)")
    axes[1].legend(fontsize=8.5, loc="lower right")
    fig.suptitle("Study 2: learning over training by replay memory size (60 runs per line; mean, 95% CI; smoothed "
                 "over 2,000 episodes)", fontsize=10.5)
    fig.text(0.5, -0.03, CREDIT, ha="center", fontsize=8)
    fig.tight_layout()
    return fig


def fig_windows(plt, cells):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for j, b in enumerate(SIZES):
        ys, es = [], []
        for key in ("M2_10k", "M2_25k", "M2"):
            g, h = gap_ci(vals(cells, b, "evolved_champion", key), vals(cells, b, "mentor", key))
            ys.append(g)
            es.append(h)
        ax.errorbar(np.array([10000, 25000, 50000]) + (j - 1) * 900, ys, yerr=es, color=MEMC[b], marker="o",
                    markersize=6, capsize=3, linewidth=1.6, linestyle="--" if b == 2000 else "-",
                    markerfacecolor="white", label=f"memory {b:,}")
    ax.axhline(0, color="0.5", linewidth=0.8, linestyle=":")
    ax.set_xlim(5000, 55000)
    ax.set_xticks([10000, 25000, 50000], ["10k", "25k", "50k\n(H3 window)"])
    ax.set_xlabel("training length (snapshot window)")
    ax.set_ylabel("gap: Evolved Champion - Mentor,\nmain measurement (hearts)")
    ax.set_title("Exploratory: the gap at each training length (95% CI, uncorrected)", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.text(0.5, -0.03, CREDIT, ha="center", fontsize=8)
    fig.tight_layout()
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUT, exist_ok=True)
    cells = groups(DATA, set(range(30, 90)), set(SIZES))
    for name, fig in (("fig_study3_gap.png", fig_gap(plt, cells)), ("fig_study3_curves.png", fig_curves(plt)),
                      ("fig_study3_windows.png", fig_windows(plt, cells))):
        path = os.path.join(OUT, name)
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("Wrote", path)


if __name__ == "__main__":
    main()
