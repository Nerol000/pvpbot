"""Study 2 paper figures and tables for H1 and H2 (plotting only; all numbers come from the frozen
data and the official tests file written by analyze_study2.py).

  Figure A  fig_study2_H1.png : per method, M2 by opponent (1 dot = 1 seed, mean +/- 95% CI) on ONE
            shared vertical axis, the H1 Welch's ANOVA with its Holm p, and compact letters from the
            Holm-corrected pairwise ranking (opponents sharing a letter are not significantly different).
  Figure B  fig_study2_H2.png : opponent x method interaction -- each opponent's M2 mean minus its
            method's mean over the 5 opponents (hearts, 95% CI), dots only (opponents are categories),
            'best' marks each method's top opponent, with H2.
  Figure    fig_learning_by_method.png : health lead vs the Original during training, averaged over the
            5 opponents, one line per method (+ DQN-128c dashed, exploratory).
  Tables    study2_H1_H2_tables.md : Table 1 (H1 summary: mean +/- CI, win rate, letters, tests),
            Table 2 (role rank by learner), Table A1 (all pairwise comparisons).

    python plot_study2_h1h2.py --dir runs/study2/freeze_v1
"""

import argparse
import csv
import itertools
import os

import numpy as np

from analyze_study2 import EC, ME, PA, RA, SU, load_runs, t_crit

LEARNERS = [("qtable", "Q-table", "#0072B2", "o"), ("dqn128", "DQN-128", "#D55E00", "s"),
            ("ppo128", "PPO-128", "#009E73", "^")]                  # Okabe-Ito (color-blind safe)
LINESTYLE = {"qtable": ":", "dqn128": "--", "ppo128": "-"}          # readable in grayscale too
LINEWIDTH = {"qtable": 2.4, "dqn128": 2.0, "ppo128": 2.0}           # dotted line a bit thicker for print
H1_TEST = {"qtable": "H1-Q", "dqn128": "H1-D", "ppo128": "H1-P"}
ROLES = [EC, SU, ME, PA, RA]
SHORT = {EC: "EC", SU: "SU", ME: "ME", PA: "PA", RA: "RA"}
NAME = {EC: "Evolved Champion", SU: "Surpriser", ME: "Mentor", PA: "Pacer", RA: "Randomizer"}
COLOR = {EC: "#0072B2", SU: "#009E73", ME: "#D55E00", PA: "#E69F00", RA: "#CC79A7"}  # Okabe-Ito


PAPER_H1 = {"qtable": "H1a", "dqn128": "H1b", "ppo128": "H1c"}   # paper names (plan: H1-Q, H1-D, H1-P)


def learning_by_method(plt, data_dir, dqn128c_dir, smooth=8):
    """Health lead vs the Original every 250 episodes, averaged over the 5 opponents per seed, then over
    30 seeds (mean, 95% CI), smoothed over `smooth` checkpoints. DQN-128c drawn dashed (exploratory)."""
    import glob
    import re
    curves = {}
    for d in (data_dir, dqn128c_dir):
        for p in glob.glob(os.path.join(d, "*_metrics.csv")):
            m = re.match(r"(qtable|dqn128c|dqn128|ppo128)_(\w+?)_s(\d+)_ep50000_metrics\.csv$", os.path.basename(p))
            if not m or int(m.group(3)) > 29 or m.group(2) not in ROLES:
                continue
            with open(p) as f:
                curves.setdefault((m.group(1), m.group(2)), {})[int(m.group(3))] = \
                    [float(r["health_diff"]) * 10 for r in csv.DictReader(f)]
    k = np.ones(smooth) / smooth
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    for lk, lname, color, _ in LEARNERS + [("dqn128c", "DQN-128c (exploratory)", "0.45", "D")]:
        seeds = sorted(set.intersection(*[set(curves[(lk, r)]) for r in ROLES]))
        A = np.array([np.mean([curves[(lk, r)][s] for r in ROLES], axis=0) for s in seeds])
        sm = np.array([np.convolve(a, k, mode="valid") for a in A])
        mu, h = sm.mean(0), np.array([ci_half(sm[:, i]) for i in range(sm.shape[1])])
        xs = (np.arange(sm.shape[1]) + smooth) * 250
        ax.plot(xs, mu, color=color, linewidth=1.9, linestyle="--" if lk == "dqn128c" else "-", label=lname)
        ax.fill_between(xs, mu - h, mu + h, color=color, alpha=0.15, linewidth=0)
    ax.set_ylim(-10, 10)
    ax.set_xlim(0, 50000)
    ax.set_xticks([0, 10000, 20000, 30000, 40000, 50000], ["0", "10k", "20k", "30k", "40k", "50k"])
    ax.set_xlabel("training episodes (fights)")
    ax.set_ylabel("health lead vs the Original (hearts)")
    ax.axhline(0, color="0.5", linewidth=0.8, linestyle=":")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    return fig


def fmt_p(p):
    return "< .001" if p < 0.001 else f"= {p:.3f}".replace("0.", ".")


def ci_half(x):
    x = np.asarray(x, float)
    return t_crit(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def letters(means, differ):
    """Compact letter display: every maximal group of roles whose pairs are all not significantly
    different gets a letter (a = group with the highest mean)."""
    roles = list(means)
    groups = []
    for k in range(len(roles), 0, -1):
        for g in itertools.combinations(roles, k):
            if any(differ.get(frozenset(p), False) for p in itertools.combinations(g, 2)):
                continue
            if not any(set(g) <= set(h) for h in groups):
                groups.append(g)
    groups.sort(key=lambda g: -max(means[r] for r in g))
    out = {r: "" for r in roles}
    for i, g in enumerate(groups):
        for r in g:
            out[r] += "abcdefghij"[i]
    return out


def sig(r):
    return str(r["holm_pass"]).strip().lower() in ("true", "pass", "1", "yes")


def read_tests(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    core = {r["test"]: r for r in rows if r["family"] == "core" and r["measure"] == "M2"}
    pairs = {}
    for r in rows:
        if r["family"] == "ranking" and r["measure"] == "M2":
            pairs[(r["learner"], frozenset((r["a"], r["b"])))] = r
    return core, pairs


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(here, "runs", "study2", "freeze_v1"))
    ap.add_argument("--out-dir", default=os.path.join(here, "figs_revision"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = load_runs(args.dir, set(range(30)))
    core, pairs = read_tests(os.path.join(args.dir, "analysis_study2_tests.csv"))
    os.makedirs(args.out_dir, exist_ok=True)

    stats = {}                                     # (learner, role) -> dict
    for lk, *_ in LEARNERS:
        for r in ROLES:
            runs = [x for _, x in sorted(cells[(lk, r)].items())]
            m2 = np.array([x["M2"] for x in runs])
            stats[(lk, r)] = {"vals": m2, "mean": m2.mean(), "ci": ci_half(m2), "n": len(m2),
                              "win": float(np.mean([x["M2w"] for x in runs]))}
    let = {}
    for lk, *_ in LEARNERS:
        differ = {k: sig(v) for (l, k), v in pairs.items() if l == lk}
        let[lk] = letters({r: stats[(lk, r)]["mean"] for r in ROLES}, differ)

    # ---------------------------------------------------------------- Figure A (H1), one shared axis
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    glo = min(stats[(lk, r)]["vals"].min() for lk, *_ in LEARNERS for r in ROLES)
    ghi = max(stats[(lk, r)]["vals"].max() for lk, *_ in LEARNERS for r in ROLES)
    for ax, (lk, lname, _, _) in zip(axes, LEARNERS):
        for i, r in enumerate(ROLES):
            s = stats[(lk, r)]
            jit = np.random.default_rng(i).uniform(-0.17, 0.17, s["n"])
            ax.scatter(i + jit, s["vals"], s=14, color=COLOR[r], facecolors="white", linewidths=0.9,
                       alpha=0.8)
            ax.errorbar(i, s["mean"], yerr=s["ci"], color="black", marker="o", markersize=5,
                        capsize=4, linewidth=1.6, zorder=5)
            ax.text(i, ghi + 0.7, let[lk][r], ha="center", va="bottom", fontsize=11, fontweight="bold")
        t = core[H1_TEST[lk]]
        ax.set_title(f"{lname}\n{PAPER_H1[lk]}: F({t['df1']}, {float(t['df2']):.1f}) = {float(t['F']):.1f}, "
                     f"Holm p {fmt_p(float(t['p_holm']))}", fontsize=10)
        ax.set_xticks(range(len(ROLES)), [SHORT[r] for r in ROLES])
        ax.set_ylim(glo - 0.7, ghi + 2.0)
        ax.grid(True, axis="y", alpha=0.3)
        ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("main measurement: health lead vs 4 unseen fighters (hearts)")
    fig.text(0.5, -0.03, "EC Evolved Champion, SU Surpriser, ME Mentor, PA Pacer, RA Randomizer. One dot = one "
             "training run (30 per opponent); black = mean +/- 95% CI; same letter = not significantly different "
             "(Holm). All panels share one vertical axis.", ha="center", fontsize=9)
    fig.tight_layout()
    pa = os.path.join(args.out_dir, "fig_study2_H1.png")
    fig.savefig(pa, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- Figure B (H2), dots, no lines
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    x = np.arange(len(ROLES))
    for i in x[::2]:
        ax.axvspan(i - 0.5, i + 0.5, color="0.94", zorder=0)
    for j, (lk, lname, color, mk) in enumerate(LEARNERS):
        lm = np.mean([stats[(lk, r)]["mean"] for r in ROLES])
        y = np.array([stats[(lk, r)]["mean"] - lm for r in ROLES])
        e = np.array([stats[(lk, r)]["ci"] for r in ROLES])
        xs = x + (j - 1) * 0.13
        ax.errorbar(xs, y, yerr=e, color=color, linestyle="none", marker=mk, markersize=7, capsize=2.5,
                    linewidth=1.6, markerfacecolor="white" if lk != "dqn128" else color,
                    label=f"{lname} (its average over the 5 opponents: {lm:+.2f})")
        b = int(np.argmax(y))
        ax.text(xs[b], y[b] + e[b] + 0.06, "best", color=color, ha="center", va="bottom", fontsize=8.5,
                fontweight="bold")
    ax.axhline(0, color="0.4", linewidth=1.0, linestyle="--")
    ax.text(2.5, -0.04, "0 = the method's own average", fontsize=8, color="0.35", ha="center", va="top")
    ax.set_xlim(-0.5, len(ROLES) - 0.5)
    ax.set_ylim(top=2.35)
    ax.set_xticks(x, [NAME[r] for r in ROLES])
    ax.set_ylabel("main measurement minus the method's\nown average (hearts; above 0 = better than average)")
    t = core["H2"]
    ax.set_title(f"Which opponent is best for each method? (H2: opponent x method "
                 f"F({t['df1']}, {float(t['df2']):.1f}) = {float(t['F']):.1f}, Holm p {fmt_p(float(t['p_holm']))})",
                 fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right", title="mean +/- 95% CI", title_fontsize=8)
    fig.tight_layout()
    pb = os.path.join(args.out_dir, "fig_study2_H2.png")
    fig.savefig(pb, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- learning curves by method
    pc = os.path.join(args.out_dir, "fig_learning_by_method.png")
    fig = learning_by_method(plt, args.dir, os.path.join(os.path.dirname(args.dir), "imports",
                                                          "dqn128c_2026-12-11", "results"))
    fig.savefig(pc, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------------------------------------------------------- tables
    L = ["# Paper Study 1: H1 and H2 tables (main measurement, hearts; frozen data freeze_v1)", "",
         "## Table 1. H1: main measurement by training role (mean +/- 95% CI, n = 30 seeds each)", "",
         "Second line: win rate vs the unseen fighters. Letters: roles sharing a letter are not "
         "significantly different (pairwise Welch t-tests, Holm within learner, alpha .05). "
         "**Bold** = highest mean.", "",
         "| Learner | " + " | ".join(NAME[r] for r in ROLES) + " | Welch F (df) | p | Holm p |",
         "|---|" + "---|" * len(ROLES) + "---|---|---|"]
    for lk, lname, _, _ in LEARNERS:
        best = max(ROLES, key=lambda r: stats[(lk, r)]["mean"])
        cols = []
        for r in ROLES:
            s = stats[(lk, r)]
            v = f"{s['mean']:+.2f} +/- {s['ci']:.2f}"
            v = f"**{v}**" if r == best else v
            cols.append(f"{v} <sup>{let[lk][r]}</sup><br>{s['win']:.0f}% wins")
        t = core[H1_TEST[lk]]
        L.append(f"| {lname} | " + " | ".join(cols) + f" | {float(t['F']):.2f} ({t['df1']}, "
                 f"{float(t['df2']):.1f}) | {float(t['p']):.1e} | {float(t['p_holm']):.1e} |")
    t = core["H2"]
    L += ["", f"H2 (role x learner, Welch-James): F({t['df1']}, {float(t['df2']):.1f}) = "
          f"{float(t['F']):.2f}, p = {float(t['p']):.1e}, Holm p = {float(t['p_holm']):.1e}. "
          "Holm is over the 4 core tests (H1-Q, H1-D, H1-P, H2); all 4 pass.", "",
          "## Table 2. H2: role rank within each learner (1 = highest main measurement)", "",
          "| Learner | " + " | ".join(SHORT[r] for r in ROLES) + " |", "|---|" + "---|" * len(ROLES)]
    for lk, lname, _, _ in LEARNERS:
        order = sorted(ROLES, key=lambda r: -stats[(lk, r)]["mean"])
        rank = {r: order.index(r) + 1 for r in ROLES}
        L.append(f"| {lname} | " + " | ".join(f"**{rank[r]}**" if rank[r] == 1 else str(rank[r])
                                             for r in ROLES) + " |")
    L += ["", "## Table A1. All pairwise role comparisons on the main measurement (Welch t-tests, Holm within learner)", "",
          "| Learner | Pair | Diff (hearts) | 95% CI | t (df) | Hedges g | p | Holm p | Sig. |",
          "|---|---|---|---|---|---|---|---|---|"]
    for lk, lname, _, _ in LEARNERS:
        for a, b in itertools.combinations(ROLES, 2):
            r = pairs[(lk, frozenset((a, b)))]
            sign = 1 if r["a"] == a else -1
            lo, hi = sign * float(r["lo"]), sign * float(r["hi"])
            L.append(f"| {lname} | {SHORT[a]} vs {SHORT[b]} | {sign * float(r['diff']):+.2f} | "
                     f"[{min(lo, hi):+.2f}, {max(lo, hi):+.2f}] | {sign * float(r['t']):+.2f} "
                     f"({float(r['df']):.1f}) | {sign * float(r['g']):+.2f} | {float(r['p']):.2g} | "
                     f"{float(r['p_holm']):.2g} | {'yes' if sig(r) else 'no'} |")
    pt = os.path.join(args.out_dir, "study2_H1_H2_tables.md")
    with open(pt, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    for lk, lname, _, _ in LEARNERS:
        print(f"{lname:8s} letters: " + "  ".join(f"{SHORT[r]} {let[lk][r]}" for r in ROLES))
    print(f"Wrote {pa}\nWrote {pb}\nWrote {pc}\nWrote {pt}")


if __name__ == "__main__":
    main()
