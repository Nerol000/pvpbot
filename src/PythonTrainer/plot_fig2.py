"""Figure 2 (Q-table learner) redrawn: (a) distinct line styles + markers so the three opponents
stay distinguishable in black-and-white print, and (b) a zoomed inset of episodes 10k-50k so the
later-training gaps are readable without cutting the early ramp from the main plot.

Bands are 95% CIs with the correct t-multiplier for n seeds (2.145 at n = 15). Plotting only.

Usage:
    python plot_fig2.py
    python plot_fig2.py --no-inset
"""

import argparse
import os

from plot_dqn_curves import ARMS, T95, load, smooth


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir",
                    default=r"C:\Users\drago\Documents\RL Runs\runs\2026-12-13_23-36-31")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--metric", default="hdiff_ema")
    ap.add_argument("--smooth", type=int, default=5, help="display rolling-mean window (1 = off)")
    ap.add_argument("--zoom-from", type=int, default=10000, help="first episode shown in the inset")
    ap.add_argument("--zoom-ylim", type=float, nargs=2, default=(-0.5, 0.35))
    ap.add_argument("--no-inset", action="store_true")
    ap.add_argument("--out", default=os.path.join(here, "figs_revision", "fig2_qtable_curves.png"))
    ap.add_argument("--title", default="Q-table Learner: Learning Performance Under Different Training Opponents")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    if not args.no_inset and args.out.endswith("fig2_qtable_curves.png"):
        args.out = args.out.replace(".png", "_zoom.png")

    fig, ax = plt.subplots(figsize=(8, 5))
    curves, n_seeds = [], 0
    for arm, label, color, ls, mk in ARMS:
        eps, Y = load(args.results_dir, args.prefix, arm, args.metric)
        n = Y.shape[0]
        n_seeds = max(n_seeds, n)
        mean = smooth(Y.mean(0), args.smooth)
        half = smooth(T95.get(n - 1, 1.96) * Y.std(0, ddof=1) / n ** 0.5, args.smooth)
        curves.append((eps, mean, half, label, color, ls, mk))
        print(f"{label:16s} seeds={n}  run-average {args.metric}={Y.mean():+.3f}")

    def draw(a, markevery, lw):
        for eps, mean, half, label, color, ls, mk in curves:
            a.fill_between(eps, mean - half, mean + half, color=color, alpha=0.15, linewidth=0)
            a.plot(eps, mean, color=color, linestyle=ls, linewidth=lw, marker=mk,
                   markevery=markevery, markersize=5, markerfacecolor="white", label=label)
        a.axhline(0.0, color="0.5", linewidth=0.8, linestyle="--")
        a.grid(True, alpha=0.3)

    draw(ax, markevery=20, lw=2.0)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"HD-EMA (health difference, mean across {n_seeds} seeds)")
    ax.set_title(args.title)

    if args.no_inset:
        ax.legend(title="shaded band: 95% confidence interval", loc="lower right")
    else:
        ax.set_ylim(-1.55, 0.45)   # free space at the bottom for the inset
        ax.legend(title="shaded band: 95% CI", loc="upper left", fontsize=9, title_fontsize=9)
        ins = ax.inset_axes([0.42, 0.05, 0.56, 0.36])
        draw(ins, markevery=20, lw=1.6)
        ins.set_xlim(args.zoom_from, curves[0][0][-1])
        ins.set_ylim(*args.zoom_ylim)
        ins.tick_params(labelsize=8)
        ins.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        ins.set_title(f"Zoom: episodes {args.zoom_from:,}+", fontsize=8, pad=2)
        ins.set_facecolor("white")
        ax.indicate_inset_zoom(ins, edgecolor="0.4")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
