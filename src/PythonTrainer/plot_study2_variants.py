"""Study 2 look-only figure variants (exploratory; the paper's Figure A / B are made by
plot_study2_h1h2.py and are not changed). All numbers from the frozen data; letters use the same
rule as the planned M2 ranking (pairwise Welch t-tests, Holm within the learner, alpha .05).

  fig_study2_H1_FCgray.png : Figure A + Fixed Champion as a separate gray marker (no letter;
                             letters and H1 test are the official 5-role ones)
  fig_study2_H1_FC6.png    : Figure A with Fixed Champion as a 6th role (15 pairs, Holm over 15;
                             6-role Welch's ANOVA) -- exploratory, not the planned test
  fig_study2_M1.png        : the same chart on M1 (training average vs the Original fighter;
                             secondary measure, uncorrected p) + Fixed Champion gray marker
  fig_study2_M1_H2.png     : the H2 interaction chart on M1

    python plot_study2_variants.py --dir runs/study2/freeze_v1
"""

import argparse
import itertools
import os

import numpy as np

from analyze_study2 import (ALPHA, EC, FC, ME, PA, RA, ROLES5, SU, holm_adjust, interaction,
                            load_runs, oneway, t_crit, vals, welch)
from plot_study2_h1h2 import COLOR, LEARNERS, NAME, SHORT, fmt_p, letters

SHORT = {**SHORT, FC: "FC"}
NAME = {**NAME, FC: "Fixed Champion"}
COLOR = {**COLOR, FC: "#555555"}
MEASURE_LABEL = {"M2": "main measurement: health lead vs 4 unseen fighters (hearts)",
                 "M1": "secondary measurement: training average vs the Original (hearts)"}
DISPLAY = {"M2": "main measurement", "M1": "secondary measurement"}


def ci_half(x):
    x = np.asarray(x, float)
    return t_crit(len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def cld(cells, lk, meas, roles):
    ws = {frozenset(p): welch(vals(cells, lk, p[0], meas), vals(cells, lk, p[1], meas))
          for p in itertools.combinations(roles, 2)}
    adj = holm_adjust({k: w["p"] for k, w in ws.items()})
    means = {r: float(np.mean(vals(cells, lk, r, meas))) for r in roles}
    return letters(means, {k: adj[k] < ALPHA for k in ws})


def dot_figure(plt, cells, meas, roles, gray_fc, title, note, out, test_label):
    fig, axes = plt.subplots(1, 3, figsize=(16 if gray_fc or FC in roles else 15, 4.9))
    for ax, (lk, lname, _, _) in zip(axes, LEARNERS):
        let = cld(cells, lk, meas, roles)
        shown = roles + ([FC] if gray_fc else [])
        data = {r: np.array(vals(cells, lk, r, meas)) for r in shown}
        top = max(v.max() for v in data.values())
        bot = min(v.min() for v in data.values())
        pad = 0.08 * (top - bot)
        for i, r in enumerate(shown):
            x = i + (0.4 if gray_fc and r == FC else 0)
            v = data[r]
            gray = gray_fc and r == FC
            jit = np.random.default_rng(i).uniform(-0.17, 0.17, len(v))
            ax.scatter(x + jit, v, s=14, color="#999999" if gray else COLOR[r], facecolors="white",
                       linewidths=0.9, alpha=0.8)
            ax.errorbar(x, v.mean(), yerr=ci_half(v), color="#777777" if gray else "black",
                        marker="D" if gray else "o", markersize=5, capsize=4, linewidth=1.6, zorder=5)
            if not gray:
                ax.text(x, top + pad, let[r], ha="center", va="bottom", fontsize=11, fontweight="bold")
        if gray_fc:
            ax.axvline(len(roles) - 0.3 + 0.4 / 2, color="0.6", linestyle=":", linewidth=1)
            ax.text(len(roles) + 0.4, top + pad, "explor.", ha="center", va="bottom", fontsize=8,
                    color="#777777")
        w = oneway(cells, lk, meas, roles)
        ax.set_title(f"{lname}\n{test_label}: Welch F({w['df1']}, {w['df2']:.1f}) = {w['F']:.1f}, "
                     f"p {fmt_p(w['p'])}", fontsize=10)
        ax.set_xticks([i + (0.4 if gray_fc and r == FC else 0) for i, r in enumerate(shown)],
                      [SHORT[r] for r in shown])
        ax.set_ylim(bot - pad, top + 3.2 * pad)
        ax.grid(True, axis="y", alpha=0.3)
        y0, y1 = ax.get_ylim()
        if y0 < 0 < y1:
            ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
        print(f"  {os.path.basename(out)} {lname:8s} " + "  ".join(
            f"{SHORT[r]} {np.mean(data[r]):+.2f}{'' if (gray_fc and r == FC) else ' ' + let[r]}"
            for r in shown))
    axes[0].set_ylabel(MEASURE_LABEL[meas])
    fig.suptitle(title, fontsize=10.5)
    fig.text(0.5, -0.04, note, ha="center", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def interaction_figure(plt, cells, meas, out):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(ROLES5))
    for j, (lk, lname, color, mk) in enumerate(LEARNERS):
        m = np.array([np.mean(vals(cells, lk, r, meas)) for r in ROLES5])
        e = np.array([ci_half(vals(cells, lk, r, meas)) for r in ROLES5])
        ax.errorbar(x + (j - 1) * 0.08, m - m.mean(), yerr=e, color=color, marker=mk, markersize=7,
                    capsize=3, linewidth=1.8, markerfacecolor="white",
                    label=f"{lname} (learner mean {m.mean():+.2f})")
    ax.axhline(0, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, [NAME[r] for r in ROLES5])
    ax.set_ylabel(f"{DISPLAY[meas]}: opponent mean minus learner mean (hearts)")
    w = interaction(cells, [l[0] for l in LEARNERS], meas)
    ax.set_title(f"{DISPLAY[meas]}: role x learner F({w['df1']}, {w['df2']:.1f}) = {w['F']:.1f}, "
                 f"p {fmt_p(w['p'])} (uncorrected)", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8.5, loc="best", title="95% CI", title_fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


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
    os.makedirs(args.out_dir, exist_ok=True)
    roles = list(ROLES5)
    legend = "EC Evolved Champion, SU Surpriser, ME Mentor, PA Pacer, RA Randomizer, FC Fixed Champion"
    outs = []

    o = os.path.join(args.out_dir, "fig_study2_H1_FCgray.png")
    dot_figure(plt, cells, "M2", roles, True,
               "H1 + Fixed Champion as reference (gray, exploratory: not in the H1 test, no letter); "
               "letters = official Holm ranking of the 5 roles",
               legend + ". p = uncorrected Welch's ANOVA over the 5 roles (Holm p: Figure A).", o, "5 roles")
    outs.append(o)

    o = os.path.join(args.out_dir, "fig_study2_H1_FC6.png")
    dot_figure(plt, cells, "M2", roles + [FC], False,
               "EXPLORATORY: main measurement with Fixed Champion as a 6th role (15 pairs, Holm within learner; "
               "not the planned 5-role test)",
               legend + ". p = 6-role Welch's ANOVA, uncorrected.", o, "6 roles")
    outs.append(o)

    o = os.path.join(args.out_dir, "fig_study2_M1.png")
    dot_figure(plt, cells, "M1", roles, True,
               "Secondary measurement: training average vs the Original fighter; letters = same "
               "rule as the main ranking (Holm within learner); FC gray = exploratory",
               legend + ". p = uncorrected Welch's ANOVA over the 5 roles (secondary tests are not "
               "Holm-corrected).", o, "5 roles")
    outs.append(o)

    o = os.path.join(args.out_dir, "fig_study2_M1_H2.png")
    interaction_figure(plt, cells, "M1", o)
    outs.append(o)
    print("\n".join(f"Wrote {p}" for p in outs))


if __name__ == "__main__":
    main()
