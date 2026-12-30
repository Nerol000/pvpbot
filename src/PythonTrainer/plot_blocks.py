"""Compact paper figures from the per-seed *_metrics.csv files (plotting only, no training).

fig_blocks.png      : average HD-EMA in each 5,000-episode block, one panel per learner.
                      Points = mean across seeds, error bars = 95% CI of the seeds' block
                      averages. Stars mark blocks where TD-Max / Improvement differ from
                      Champion (Welch t-test, Bonferroni-corrected over the blocks).
fig_interaction.png : lead over Champion (arm minus Champion, average HD-EMA over training)
                      for each learner with 95% CI, i.e. the H3 reversal in one panel.

    python plot_blocks.py --qtable-dir ..\\2026-09-06_22-06-55 --dqn-dir runs/study1/dqn_e250
"""

import argparse
import csv
import glob
import math
import os

from analyze import _betai, welch_ttest

ARMS = ["champion", "teacher", "improve"]
STYLE = {"champion": ("Champion", "#1f77b4"),
         "teacher": ("TD-Max", "#2ca02c"),
         "improve": ("Improvement", "#d62728")}


def t_crit(df, alpha=0.05):
    """Two-sided Student-t critical value (bisection on the same p-value math as analyze.py)."""
    lo, hi = 0.0, 100.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if _betai(df / 2.0, 0.5, df / (df + mid * mid)) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def mean(v):
    return sum(v) / len(v)


def se(v):
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v))


def load(results_dir, prefix, episodes, metric):
    """{arm: [[(episode, value), ...] per seed]}"""
    out = {}
    for arm in ARMS:
        runs = []
        for p in sorted(glob.glob(os.path.join(results_dir, f"{prefix}{arm}_s*_ep{episodes}_metrics.csv"))):
            with open(p, newline="", encoding="utf-8") as f:
                runs.append([(int(r["episode"]), float(r[metric])) for r in csv.DictReader(f)])
        if not runs:
            raise SystemExit(f"no {prefix}{arm}_s*_ep{episodes}_metrics.csv in {results_dir!r}")
        out[arm] = runs
    return out


def block_means(runs, block, episodes):
    """[[block averages] per seed]"""
    n = episodes // block
    res = []
    for run in runs:
        sums, cnt = [0.0] * n, [0] * n
        for ep, v in run:
            b = min((ep - 1) // block, n - 1)
            sums[b] += v
            cnt[b] += 1
        res.append([s / c for s, c in zip(sums, cnt)])
    return res


def run_means(runs):
    return [mean([v for _, v in run]) for run in runs]


def plot_blocks(plt, data, args):
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory

    nb = args.episodes // args.block
    alpha = 0.05 / nb
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    centers = [(b + 0.5) * args.block / 1000 for b in range(nb)]
    dodge = args.block / 1000 * 0.15
    for ax, (title, runs) in zip(axes, data.items()):
        blocks = {arm: block_means(runs[arm], args.block, args.episodes) for arm in ARMS}
        lo_all, hi_all = [], []
        print(f"\n{title}: block p-values vs Champion (Bonferroni alpha = {alpha:.4f})")
        for i, arm in enumerate(ARMS):
            label, color = STYLE[arm]
            ms, hs = [], []
            for b in range(nb):
                v = [s[b] for s in blocks[arm]]
                ms.append(mean(v))
                hs.append(t_crit(len(v) - 1) * se(v))
            xs = [c + (i - 1) * dodge for c in centers]
            ax.errorbar(xs, ms, yerr=hs, color=color, marker="o", ms=4, lw=1.6, capsize=3, label=label)
            lo_all += [m - h for m, h in zip(ms, hs)]
            hi_all += [m + h for m, h in zip(ms, hs)]
        span = max(hi_all) - min(lo_all)
        ax.set_ylim(min(lo_all) - 0.22 * span, max(hi_all) + 0.08 * span)
        tr = blended_transform_factory(ax.transData, ax.transAxes)
        for row, arm in enumerate(["teacher", "improve"]):
            ps = []
            for b in range(nb):
                p = welch_ttest([s[b] for s in blocks[arm]], [s[b] for s in blocks["champion"]])[2]
                ps.append(p)
                if p < alpha:
                    ax.plot(centers[b], 0.04 + 0.06 * row, marker="*", ms=8, color=STYLE[arm][1],
                            transform=tr, clip_on=False)
            print(f"  {STYLE[arm][0]:16s} " + " ".join(f"{p:.1e}" for p in ps))
        ax.axhline(0.0, color="gray", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("Training episode (thousands)")
        ax.set_xticks([b * args.block / 1000 for b in range(nb + 1)])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Average HD-EMA in each 5,000-episode block")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], ls="", marker="*", ms=8, color="black"))
    labels.append(f"differs from Champion (p < {alpha:.3g})")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = os.path.join(args.out, "fig_blocks.png")
    fig.savefig(path, dpi=200)
    print("wrote", path)


def plot_interaction(plt, data, args):
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    learners = list(data)
    avg = {name: {arm: run_means(runs[arm]) for arm in ARMS} for name, runs in data.items()}
    print("\nLead over Champion (average HD-EMA over training), 95% CI:")
    contrasts = {}
    for i, arm in enumerate(["teacher", "improve"]):
        label, color = STYLE[arm]
        ms, hs = [], []
        for name in learners:
            a, c = avg[name][arm], avg[name]["champion"]
            _, df, p = welch_ttest(a, c)
            d, s = mean(a) - mean(c), math.sqrt(se(a) ** 2 + se(c) ** 2)
            ms.append(d)
            hs.append(t_crit(df) * s)
            contrasts[(arm, name)] = (d, s)
            print(f"  {label:16s} {name:18s} {d:+.3f} +- {hs[-1]:.3f}  p={p:.2g}")
        xs = [x + (i - 0.5) * 0.08 for x in range(len(learners))]
        ax.errorbar(xs, ms, yerr=hs, color=color, marker="o", ms=6, lw=2, capsize=4, label=label)
        (d0, s0), (d1, s1) = contrasts[(arm, learners[0])], contrasts[(arm, learners[1])]
        z = (d0 - d1) / math.sqrt(s0 ** 2 + s1 ** 2)
        print(f"  reversal (difference of leads) {d0 - d1:+.3f}  z={z:.1f}  p={math.erfc(abs(z) / math.sqrt(2)):.2g}")
    ax.axhline(0.0, color=STYLE["champion"][1], lw=1.5, ls="--", label="Champion (reference)")
    ax.set_xticks(range(len(learners)))
    ax.set_xticklabels([n.split(" ", 1)[1] if " " in n else n for n in learners])
    ax.set_xlim(-0.4, len(learners) - 0.6)
    ax.set_ylabel("Lead over Champion-trained learners\n(average HD-EMA)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    path = os.path.join(args.out, "fig_interaction.png")
    fig.savefig(path, dpi=200)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtable-dir", required=True, help="folder with <arm>_s<N>_ep<E>_metrics.csv")
    ap.add_argument("--dqn-dir", required=True, help="folder with <prefix><arm>_s<N>_ep<E>_metrics.csv")
    ap.add_argument("--qtable-prefix", default="")
    ap.add_argument("--dqn-prefix", default="dqn_mt_")
    ap.add_argument("--episodes", type=int, default=50000)
    ap.add_argument("--block", type=int, default=5000)
    ap.add_argument("--metric", default="hdiff_ema")
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    data = {"(a) Q-table learner": load(args.qtable_dir, args.qtable_prefix, args.episodes, args.metric),
            "(b) DQN learner": load(args.dqn_dir, args.dqn_prefix, args.episodes, args.metric)}
    plot_blocks(plt, data, args)
    plot_interaction(plt, data, args)


if __name__ == "__main__":
    main()
