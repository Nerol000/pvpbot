"""HD-EMA learning curves for the DQN learner (Champion vs TD-Max vs Improvement), Figure-2 style.

Reads the per-seed metrics files directly (no agg_*.csv needed) and draws the mean across seeds
with a 95% confidence band (t-multiplier for df = n_seeds - 1). Plotting only.

Usage:
    python plot_dqn_curves.py
    python plot_dqn_curves.py --smooth 5
"""

import argparse
import csv
import glob
import os

import numpy as np

ARMS = [  # (code tag, legend label, color, linestyle, marker) -- colors match Figure 2
    ("champion", "Champion FSM", "#1f77b4", "-", "o"),
    ("teacher", "TD-Max FSM", "#2ca02c", "--", "s"),
    ("improve", "Improvement FSM", "#d62728", ":", "^"),
]
T95 = {9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
       16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}


def load(results_dir, prefix, arm, metric):
    files = sorted(glob.glob(os.path.join(results_dir, "**", f"{prefix}{arm}_s*_ep50000_metrics.csv"),
                             recursive=True))
    if not files:
        raise SystemExit(f"no metrics files for {prefix}{arm} in {results_dir!r}")
    runs = []
    for f in files:
        with open(f, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        runs.append(([int(r["episode"]) for r in rows], [float(r[metric]) for r in rows]))
    n = min(len(r[0]) for r in runs)
    return np.array(runs[0][0][:n]), np.array([r[1][:n] for r in runs])


def smooth(v, w):
    if w <= 1:
        return v
    k = np.ones(w)
    return np.convolve(v, k, "same") / np.convolve(np.ones_like(v), k, "same")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(here, "runs", "study1", "dqn_e250"))
    ap.add_argument("--prefix", default="dqn_mt_")
    ap.add_argument("--metric", default="hdiff_ema")
    ap.add_argument("--smooth", type=int, default=1, help="display rolling-mean window (1 = off)")
    ap.add_argument("--out", default=os.path.join(here, "figs_revision", "fig_dqn_curves.png"))
    ap.add_argument("--title", default="DQN Learning Performance Under Different Training Opponents")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    n_seeds = 0
    for arm, label, color, ls, mk in ARMS:
        eps, Y = load(args.results_dir, args.prefix, arm, args.metric)
        n = Y.shape[0]
        n_seeds = max(n_seeds, n)
        mean = Y.mean(0)
        half = T95.get(n - 1, 1.96) * Y.std(0, ddof=1) / np.sqrt(n)
        mean, half = smooth(mean, args.smooth), smooth(half, args.smooth)
        plt.fill_between(eps, mean - half, mean + half, color=color, alpha=0.18, linewidth=0)
        plt.plot(eps, mean, color=color, linestyle=ls, linewidth=2.2, marker=mk,
                 markevery=max(1, len(eps) // 10), markersize=6, label=label)
        print(f"{label:16s} seeds={n}  run-average {args.metric}={Y.mean():+.3f}  "
              f"final={mean[-1]:+.3f}")

    plt.axhline(0.0, color="0.6", linewidth=0.8, linestyle="--")
    plt.xlabel("Training episode")
    plt.ylabel(f"HD-EMA (health difference, mean across {n_seeds} seeds)")
    plt.title(args.title)
    plt.legend(title="shaded band: 95% confidence interval", loc="lower right")
    plt.grid(True, alpha=0.3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
