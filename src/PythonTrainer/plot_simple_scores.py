"""Study 1 redrawn with the simpler scores proposed for Study 2 (plotting only, no new runs):
  - Health lead (hearts): learner's hearts minus the evaluator's hearts at the end of each test
    fight (10 hearts = full health), averaged over the 50 test fights at each checkpoint.
  - Win rate (%): share of the 50 test fights the learner won.
Rows: Q-table, DQN. Columns: learning curves (rolling mean over --smooth checkpoints, 95% CI band)
and one dot per seed for the run average (the number each statistical test would use).

    python plot_simple_scores.py
"""

import argparse
import os

import numpy as np

from analyze import welch_ttest
from plot_dqn_curves import T95, load, smooth

HEARTS = 10.0  # MAX_HEALTH = 20 health points = 10 hearts; health_diff is stored as a fraction of 20
ROLES = [  # (Study 1 code tag, new name, color, linestyle, marker)
    ("champion", "Champion", "#1f77b4", "-", "o"),
    ("teacher", "Surpriser", "#2ca02c", "--", "s"),
    ("improve", "Mentor", "#d62728", ":", "^"),
]
LEARNERS = [  # (row label, results dir, file prefix)
    ("Q-table", r"C:\Users\drago\Documents\RL Runs\runs\2026-12-13_23-36-31", ""),
    ("DQN (128 units)", "runs/study1/dqn_e250", "dqn_mt_"),
]
SCORES = [  # (metric column, axis label, scale)
    ("health_diff", "Health lead (hearts)", HEARTS),
    ("win_rate", "Win rate (%)", 100.0),
]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--smooth", type=int, default=9, help="rolling mean over N checkpoints (display only)")
    ap.add_argument("--max-ckpt", type=int, default=200, help="checkpoints used (200 x 250 = 50k episodes)")
    ap.add_argument("--out", default=os.path.join(here, "figs_revision", "fig_simple_scores_study1.png"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, axes = plt.subplots(len(LEARNERS), 4, figsize=(17, 8.5),
                             gridspec_kw={"width_ratios": [3, 1.2, 3, 1.2]})
    for row, (lname, d, prefix) in enumerate(LEARNERS):
        d = d if os.path.isabs(d) else os.path.join(here, d)
        for col, (metric, ylabel, scale) in enumerate(SCORES):
            ax_c, ax_d = axes[row, 2 * col], axes[row, 2 * col + 1]
            avgs = {}
            for i, (tag, name, color, ls, mk) in enumerate(ROLES):
                eps, Y = load(d, prefix, tag, metric)
                Y = Y[:, :args.max_ckpt] * scale
                eps = eps[:args.max_ckpt]
                n = Y.shape[0]
                S = np.array([smooth(y, args.smooth) for y in Y])  # band matches the plotted (smoothed) line
                mean = S.mean(0)
                half = T95.get(n - 1, 1.96) * S.std(0, ddof=1) / n ** 0.5
                ax_c.fill_between(eps, mean - half, mean + half, color=color, alpha=0.15, linewidth=0)
                ax_c.plot(eps, mean, color=color, linestyle=ls, linewidth=1.8, marker=mk,
                          markevery=25, markersize=5, markerfacecolor="white", label=name)
                a = Y.mean(1)
                avgs[name] = a
                jitter = np.random.default_rng(i).uniform(-0.15, 0.15, n)
                ax_d.scatter(i + jitter, a, color=color, marker=mk, s=18, facecolors="white", linewidths=1)
                ax_d.errorbar(i + 0.32, a.mean(), yerr=T95.get(n - 1, 1.96) * a.std(ddof=1) / n ** 0.5,
                              color=color, marker="_", markersize=12, capsize=3, linewidth=1.5)
            if metric == "health_diff":
                ax_c.axhline(0.0, color="0.5", linewidth=0.8, linestyle="--")
                ax_d.axhline(0.0, color="0.5", linewidth=0.8, linestyle="--")
            else:
                ax_c.axhline(50.0, color="0.5", linewidth=0.8, linestyle="--")
                ax_d.axhline(50.0, color="0.5", linewidth=0.8, linestyle="--")
            ax_c.grid(True, alpha=0.3)
            ax_c.set_ylabel(ylabel)
            ax_c.set_title(f"{lname}: {ylabel.split(' (')[0].lower()} during training", fontsize=10)
            ax_c.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
            if row == len(LEARNERS) - 1:
                ax_c.set_xlabel("Training episode")
            if row == 0 and col == 0:
                ax_c.legend(loc="lower right", fontsize=9, title="shaded: 95% CI", title_fontsize=8)
            ax_d.set_xticks(range(len(ROLES)), [r[1] for r in ROLES], fontsize=8)
            ax_d.set_xlim(-0.5, len(ROLES) - 0.3)
            ax_d.grid(True, axis="y", alpha=0.3)
            ax_d.set_title("Run average\n(1 dot = 1 seed)", fontsize=9)

            ch = avgs["Champion"]
            print(f"{lname:16s} {ylabel:22s} " + "  ".join(
                f"{k} {v.mean():+6.2f}" for k, v in avgs.items()))
            for k in ("Surpriser", "Mentor"):
                t, df, p = welch_ttest(list(avgs[k]), list(ch))
                print(f"{'':16s}   {k} vs Champion: diff {avgs[k].mean() - ch.mean():+.2f}  "
                      f"t={t:+.2f} df={df:.1f} p={p:.4f}")
            t, df, p = welch_ttest(list(avgs["Mentor"]), list(avgs["Surpriser"]))
            print(f"{'':16s}   Mentor vs Surpriser: diff {avgs['Mentor'].mean() - avgs['Surpriser'].mean():+.2f}  "
                  f"t={t:+.2f} df={df:.1f} p={p:.4f}")

    fig.suptitle("Study 1 with simpler scores: evaluation every 250 episodes, 50 fights vs the "
                 "Original fighter (15 seeds per opponent)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
