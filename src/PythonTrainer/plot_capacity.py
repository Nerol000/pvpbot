"""Experiment 2 (capacity sweep) figure and statistics, plotting only (no training).

Compares the lead of each learner-centric opponent over Champion, A(c) = mean HD-EMA(arm) minus
mean HD-EMA(Champion), across learners of increasing capacity:
    Q-table (48 states) | DQN hidden 8 | 16 | 32 | 128 (the paper's DQN)
and fits A(c) = a - b*log2(c) over the DQN sizes; the crossover capacity is c* = 2^(a/b).
CIs on b and c* come from a seed bootstrap (seeds resampled within each size x arm cell).

fig_capacity.png : (a) average HD-EMA per opponent per learner, (b) lead over Champion with fit.

Full results (all runs must have reached --upto):
    python plot_capacity.py
Preview on partial runs, every learner truncated to the same first E episodes:
    python plot_capacity.py --upto 2500
"""

import argparse
import csv
import glob
import math
import os
import re

import numpy as np

from analyze import welch_ttest
from plot_blocks import ARMS, STYLE, mean, se, t_crit

QTABLE_DIR = r"C:\Users\drago\Documents\RL Runs\runs\2026-12-12_23-36-31"


def load_cell(results_dir, prefix, arm, episodes, upto):
    """Per-seed average of the metric over evals with episode <= upto. Runs that have not
    reached `upto` yet are skipped. Returns ({seed: value}, n_skipped)."""
    vals, skipped = {}, 0
    pat = os.path.join(results_dir, f"{prefix}{arm}_s*_ep{episodes}_metrics.csv")
    for p in glob.glob(pat):
        seed = int(re.search(r"_s(\d+)_ep", os.path.basename(p)).group(1))
        with open(p, newline="", encoding="utf-8") as f:
            rows = [(int(r["episode"]), float(r["hdiff_ema"])) for r in csv.DictReader(f)]
        if not rows or rows[-1][0] < upto:
            skipped += 1
            continue
        vals[seed] = mean([v for ep, v in rows if ep <= upto])
    return vals, skipped


def lead(arm_vals, champ_vals):
    """(difference of means, 95% CI half-width, Welch p); CI/p are nan when n < 2."""
    d = mean(arm_vals) - mean(champ_vals)
    if len(arm_vals) < 2 or len(champ_vals) < 2:
        return d, float("nan"), float("nan")
    _, df, p = welch_ttest(arm_vals, champ_vals)
    return d, t_crit(df) * math.sqrt(se(arm_vals) ** 2 + se(champ_vals) ** 2), p


def fit(x, y, w=None):
    """Weighted least squares for y = a - b*x. Returns (a, b)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    X = np.stack([np.ones_like(x), -x], 1)
    a, b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    return a, b


def crossover(a, b):
    return 2.0 ** (a / b) if b > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qtable-dir", default=QTABLE_DIR)
    ap.add_argument("--dqn-dir", default="runs/study1/dqn_e250", help="paper DQN runs (hidden 128)")
    ap.add_argument("--capacity-dir", default="runs/study1/dqn_capacity")
    ap.add_argument("--hidden", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--episodes", type=int, default=50000, help="episode count in the file names")
    ap.add_argument("--upto", type=int, default=None, help="use evals <= this episode (default: all)")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="figs_revision")
    args = ap.parse_args()
    upto = args.upto or args.episodes

    sizes = sorted(args.hidden) + [128]
    learners = [("Q-table", args.qtable_dir, "")]
    learners += [(f"DQN h{h}", args.capacity_dir, f"dqn_mt_h{h}_") for h in sorted(args.hidden)]
    learners += [("DQN h128", args.dqn_dir, "dqn_mt_")]

    data = {}
    print(f"Average HD-EMA over evals <= {upto} (mean +- SE, n seeds)")
    for name, d, prefix in learners:
        data[name] = {}
        cells = []
        for arm in ARMS:
            vals, skipped = load_cell(d, prefix, arm, args.episodes, upto)
            data[name][arm] = vals
            v = list(vals.values())
            s = f"{mean(v):+.3f} +- {se(v):.3f}" if len(v) > 1 else (f"{v[0]:+.3f}" if v else "   -   ")
            cells.append(f"{STYLE[arm][0]:11s} {s:16s} n={len(v):2d}" + (f" ({skipped} unfinished)" if skipped else ""))
        print(f"  {name:9s} " + " | ".join(cells))

    missing = [(n, a) for n in data for a in ARMS if not data[n][a]]
    if missing:
        raise SystemExit(f"no finished runs for {missing}; try a smaller --upto")

    print("\nLead over Champion, A = arm - Champion (95% CI, Welch p)")
    leads = {}
    for name, _, _ in learners:
        row = []
        for arm in ("teacher", "improve"):
            d, h, p = lead(list(data[name][arm].values()), list(data[name]["champion"].values()))
            leads[(name, arm)] = (d, h, p)
            row.append(f"{STYLE[arm][0]:11s} {d:+.3f} +- {h:.3f}  p={p:.2g}")
        print(f"  {name:9s} " + " | ".join(row))

    rng = np.random.default_rng(0)
    x = np.log2(sizes)
    fits = {}
    print(f"\nFit over DQN sizes {sizes}: A(c) = a - b*log2(c), crossover c* = 2^(a/b)")
    for arm in ("teacher", "improve"):
        names = [f"DQN h{c}" for c in sizes]
        y = [leads[(n, arm)][0] for n in names]
        hw = [leads[(n, arm)][1] for n in names]
        w = None if any(math.isnan(h) or h == 0 for h in hw) else [1.0 / h ** 2 for h in hw]
        a, b = fit(x, y, w)
        boot_b, boot_c = [], []
        if all(min(len(data[n][arm]), len(data[n]["champion"])) >= 3 for n in names):
            for _ in range(args.boot):
                yb = []
                for n in names:
                    av, cv = np.array(list(data[n][arm].values())), np.array(list(data[n]["champion"].values()))
                    yb.append(rng.choice(av, av.size).mean() - rng.choice(cv, cv.size).mean())
                ab, bb = fit(x, yb, w)
                boot_b.append(bb)
                boot_c.append(crossover(ab, bb))
        fits[arm] = (a, b)
        line = f"  {STYLE[arm][0]:11s} a={a:+.3f} b={b:+.3f}  c*={crossover(a, b):.1f}"
        if boot_b:
            bb, bc = np.array(boot_b), np.array(boot_c)
            ok = bc[~np.isnan(bc)]
            line += (f"  | b 95% CI [{np.percentile(bb, 2.5):+.3f}, {np.percentile(bb, 97.5):+.3f}],"
                     f" P(b>0)={np.mean(bb > 0):.3f}")
            if ok.size:
                line += f", c* 95% CI [{np.percentile(ok, 2.5):.1f}, {np.percentile(ok, 97.5):.1f}]"
        else:
            line += "  | bootstrap skipped (need >= 3 seeds per cell)"
        print(line)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    # x positions: Q-table set apart on the left, DQN sizes on a log2 axis.
    xpos = {"Q-table": 1.5, **{f"DQN h{c}": math.log2(c) for c in sizes}}
    ticks = [xpos[n] for n, _, _ in learners]
    ticklabels = ["Q-table\n(48 states)"] + [str(c) for c in sizes]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    for i, arm in enumerate(ARMS):
        label, color = STYLE[arm]
        for name, _, _ in learners:
            v = list(data[name][arm].values())
            h = t_crit(len(v) - 1) * se(v) if len(v) > 1 else 0.0
            ax1.errorbar(xpos[name] + (i - 1) * 0.12, mean(v), yerr=h, color=color, marker="o", ms=5,
                         capsize=3, lw=1.6, label=label if name == "Q-table" else None)
        dq = [f"DQN h{c}" for c in sizes]
        ax1.plot([xpos[n] + (i - 1) * 0.12 for n in dq], [mean(list(data[n][arm].values())) for n in dq],
                 color=color, lw=1.2, alpha=0.7)
    ax1.set_ylim(-1.1, 1.1)   # HD-EMA is bounded in [-1, 1]
    ax1.set_ylabel("Average HD-EMA during training")
    ax1.set_title("(a) Learner performance by opponent")

    xs_fit = np.linspace(min(x) - 0.3, max(x) + 0.3, 100)
    for i, arm in enumerate(("teacher", "improve")):
        label, color = STYLE[arm]
        for name, _, _ in learners:
            d, h, _ = leads[(name, arm)]
            ax2.errorbar(xpos[name] + (i - 0.5) * 0.12, d, yerr=0 if math.isnan(h) else h, color=color,
                         marker="o", ms=5, capsize=3, lw=1.6, label=label if name == "Q-table" else None)
        a, b = fits[arm]
        ax2.plot(xs_fit, a - b * xs_fit, color=color, ls=":", lw=1.4)
        cs = crossover(a, b)
        if not math.isnan(cs) and min(x) - 0.3 <= math.log2(cs) <= max(x) + 0.3:
            ax2.axvline(math.log2(cs), color=color, lw=0.8, ls="--", alpha=0.6)
    ax2.axhline(0.0, color=STYLE["champion"][1], lw=1.5, ls="--", label="Champion (reference)")
    ax2.set_ylabel("Lead over Champion-trained learners\n(average HD-EMA)")
    ax2.set_title("(b) Lead over Champion, with fit over DQN sizes")

    for ax in (ax1, ax2):
        ax.set_xticks(ticks)
        ax.set_xticklabels(ticklabels)
        ax.axvline(2.25, color="0.5", lw=0.8)
        ax.set_xlabel("Learner (DQN hidden units per layer)")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8, loc="best")
    if upto < args.episodes:
        fig.suptitle(f"PREVIEW: first {upto:,} episodes only", color="red")
    fig.tight_layout()
    path = os.path.join(args.out, "fig_capacity.png" if upto == args.episodes else f"fig_capacity_preview_{upto}.png")
    fig.savefig(path, dpi=200)
    print("\nwrote", path)


if __name__ == "__main__":
    main()
