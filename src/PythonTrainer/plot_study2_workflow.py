"""Figure 1 (workflow diagram) of the paper: paper Study 1 pipeline (project files "study2") + paper
Study 2 box (project files "study3"). Descriptive only (no data).

    python plot_study2_workflow.py            # -> figs_revision/fig_study2_workflow.png (300 dpi)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "figs_revision" / "fig_study2_workflow.png"
FILL, EDGE, TEXT = "#DCE9F5", "#1F3A5F", "#111111"
S3FILL = "#FFF4E0"
ARROW = "#1F5A85"


def box(ax, x0, y0, x1, y1, title, body, fill=FILL, dashed=False, title_size=10.5, body_size=8.4):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec=EDGE, lw=1.4, ls="--" if dashed else "-"))
    cx = (x0 + x1) / 2
    ax.text(cx, y1 - 2.0, title, ha="center", va="top", fontsize=title_size, weight="bold", color=TEXT)
    ax.text(cx, y1 - 5.0, body, ha="center", va="top", fontsize=body_size, color=TEXT, linespacing=1.35)


def arrow(ax, p0, p1, label=None, rad=0.0, lpos=None, ls="-", ha="center"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=ARROW,
                                 connectionstyle=f"arc3,rad={rad}", ls=ls))
    if label:
        x, y = lpos if lpos else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        ax.text(x, y, label, fontsize=8.3, color=ARROW, ha=ha, va="center", style="italic", linespacing=1.3)


fig, ax = plt.subplots(figsize=(11.5, 8.6))
ax.set_xlim(-16, 100)
ax.set_ylim(4, 100)
ax.axis("off")

# --- paper Study 1 main column
box(ax, 14, 87, 60, 99, "Training opponent (5 roles)",
    "Evolved Champion, Surpriser, Mentor, Pacer, Randomizer\n"
    "each picks its fighting style (genome) with its own reward")
box(ax, 14, 67, 60, 78, "Train one learner: 50,000 episodes",
    "Q-table, DQN-128 or PPO-128\nrandom start: 4-12 blocks apart, random facing")
box(ax, 66, 63, 98, 80, "Every 250 episodes",
    "freeze learner, 50 fights vs the\nOriginal fighter (set A) \u2192\nsecondary measurement; save a\n"
    "snapshot of the learner", body_size=8.2)
box(ax, 14, 46, 60, 58.5, "Final test (after 50,000 episodes)",
    "last 20 snapshots vs 5 fighters: the Original +\n4 unseen (defensive, strafer, beginner, aggressive)\n"
    "main measurement = average health lead vs the 4 unseen")
box(ax, 14, 28, 60, 38.5, "Study 1: repeat for every combination",
    "5 roles \u00d7 3 learners \u00d7 30 seeds = 450 runs\n(+ Fixed Champion, exploratory: 90 runs)")
box(ax, 14, 7, 60, 20, "Study 1 statistics",
    "H1: Welch's ANOVA over the 5 roles, per learner\nH2: Welch-James role \u00d7 learner interaction\n"
    "Holm correction over the 4 tests")

arrow(ax, (37, 86.4), (37, 78.6), "fights", lpos=(39.5, 82.5), ha="left")
arrow(ax, (14, 72), (14, 93), "fight results \u2192\nopponent's reward \u2192\nnew style", rad=-0.55,
      lpos=(-1.5, 82.5))
arrow(ax, (60.6, 72.5), (65.4, 72.5))
arrow(ax, (82, 80.8), (60.6, 94), "Mentor only: change in\nthe learner's score on a\nseparate set B of fights",
      rad=0.25, lpos=(85, 91))
arrow(ax, (37, 66.4), (37, 59.1))
arrow(ax, (37, 45.4), (37, 39.1))
arrow(ax, (37, 27.4), (37, 20.6))

# --- paper Study 2 box
box(ax, 66, 12, 98, 38.5, "Study 2 (same pipeline)",
    "one change: DQN-128's replay memory\n100,000 / 5,000 / 2,000 transitions\n"
    "opponent: Evolved Champion or Mentor\n60 new seeds per group = 360 runs\n\n"
    "H3: does a smaller memory shrink\nEvolved Champion's lead\nover Mentor (main measurement)?\n"
    "Welch-James contrast, single test", fill=S3FILL, dashed=True, body_size=8.3)

fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("Wrote", OUT)
