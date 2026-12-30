"""Study 2 H1 figure (plotting only; numbers come from analyze_study2.load_runs).

One row per core learner (Q-table, DQN-128, PPO-128), 5 compared roles (Fixed Champion is
exploratory and left out, as in the H1 tests):
  left : learning curves -- health lead in hearts vs the Original fighter (set A, 50 fights every
         250 episodes), mean over the 30 seeds of a role, shaded 95% CI, 5-point moving average
         (display only), like Study 1's Figure 2.
  right: the H1 measure M2 -- final test vs the 4 unseen fighters (hearts, final snapshot window);
         one dot per seed, mean +/- 95% CI, and the learner's Welch's ANOVA over the 5 roles
         (uncorrected p; the Holm decision is in analyze_study2's full report).

    python plot_study2_h1.py --dir runs/study2/main
"""

import argparse
import os

import numpy as np

from analyze_study2 import EC, ME, PA, RA, SU, load_runs, oneway, t_crit

LEARNERS = [("qtable", "Q-table"), ("dqn128", "DQN-128"), ("ppo128", "PPO-128")]
ROLES = [  # (role, label, color, linestyle, marker)
    (EC, "Evolved Champion", "#1f77b4", "-", "o"),
    (SU, "Surpriser", "#2ca02c", "--", "s"),
    (ME, "Mentor", "#d62728", "-", "^"),
    (PA, "Pacer", "#ff7f0e", "-.", "D"),
    (RA, "Randomizer", "#9467bd", ":", "v"),
]
SHORT = {EC: "EC", SU: "SU", ME: "ME", PA: "PA", RA: "RA"}


def smooth(y, k):
    if k <= 1:
        return np.asarray(y, float)
    y = np.asarray(y, float)
    pad = np.concatenate([np.full(k // 2, y[0]), y, np.full(k - 1 - k // 2, y[-1])])
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def ci_half(x):
    x = np.asarray(x, float)
    return t_crit(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(here, "runs", "study2", "main"))
    ap.add_argument("--seeds", default="0-29")
    ap.add_argument("--smooth", type=int, default=5, help="moving average over N checkpoints (display only)")
    ap.add_argument("--out", default=os.path.join(here, "figs_revision", "fig_study2_h1.png"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    lo, _, hi = args.seeds.partition("-")
    cells = load_runs(args.dir, set(range(int(lo), int(hi or lo) + 1)))

    fig, axes = plt.subplots(len(LEARNERS), 2, figsize=(14, 4.2 * len(LEARNERS)),
                             gridspec_kw={"width_ratios": [3, 1.4]})
    for row, (lkey, lname) in enumerate(LEARNERS):
        ax_c, ax_d = axes[row]
        print(f"{lname}")
        for i, (role, label, color, ls, mk) in enumerate(ROLES):
            runs = cells.get((lkey, role), {})
            if not runs:
                continue
            Y = np.array([r["curve"] for _, r in sorted(runs.items())])
            n = Y.shape[0]
            eps = 250 * np.arange(1, Y.shape[1] + 1)
            S = np.array([smooth(y, args.smooth) for y in Y])     # band matches the plotted line
            m = S.mean(0)
            h = t_crit(n - 1) * S.std(0, ddof=1) / np.sqrt(n)
            ax_c.fill_between(eps, m - h, m + h, color=color, alpha=0.15, linewidth=0)
            ax_c.plot(eps, m, color=color, linestyle=ls, linewidth=1.8, marker=mk, markevery=25,
                      markersize=5, markerfacecolor="white", label=label)

            m2 = np.array([r["M2"] for _, r in sorted(runs.items())])
            jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(m2))
            ax_d.scatter(i + jit, m2, color=color, marker=mk, s=16, facecolors="white", linewidths=1)
            ax_d.errorbar(i + 0.32, m2.mean(), yerr=ci_half(m2), color=color, marker="_",
                          markersize=12, capsize=3, linewidth=1.8)
            print(f"  {SHORT[role]}  M2 {m2.mean():+.2f} +/- {ci_half(m2):.2f} hearts (n={len(m2)})")

        y0, y1 = ax_c.get_ylim()
        if y0 < 0 < y1:
            ax_c.axhline(0.0, color="0.5", linewidth=0.8, linestyle="--")
        ax_c.grid(True, alpha=0.3)
        ax_c.set_ylabel("Health lead (hearts)")
        ax_c.set_title(f"{lname}: training curve vs the Original fighter", fontsize=10)
        ax_c.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ax_c.set_xlim(0, 50000)
        if row == len(LEARNERS) - 1:
            ax_c.set_xlabel("Training episode")
        if row == 0:
            ax_c.legend(loc="lower right", fontsize=8.5, title="shaded band: 95% CI",
                        title_fontsize=8, ncol=2)

        w = oneway(cells, lkey, "M2")
        h1 = (f"H1: Welch F({w['df1']}, {w['df2']:.1f}) = {w['F']:.1f}, p = {w['p']:.1g}"
              if w else "H1: not computable")
        print(f"  {h1}")
        y0, y1 = ax_d.get_ylim()
        if y0 < 0 < y1:
            ax_d.axhline(0.0, color="0.5", linewidth=0.8, linestyle="--")
        ax_d.set_xticks(range(len(ROLES)), [SHORT[r[0]] for r in ROLES])
        ax_d.set_xlim(-0.5, len(ROLES) - 0.3)
        ax_d.grid(True, axis="y", alpha=0.3)
        ax_d.set_ylabel("M2: final test vs 4 unseen fighters (hearts)", fontsize=9)
        ax_d.set_title(f"{lname}: H1 measure (1 dot = 1 seed)\n{h1}", fontsize=9)

    fig.suptitle("Study 2, H1: does the training opponent's role change how well the learner fights? "
                 "(30 seeds per role)", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
