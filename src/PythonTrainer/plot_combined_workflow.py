"""Combined workflow diagram for the paper's Study 1 (project files "study2") and Study 2 (project
files "study3"): the shared training/test steps once, then one branch per study. No dashed boxes.
Descriptive only (no data).

    python plot_combined_workflow.py          # -> figs_revision/fig_combined_workflow.png (300 dpi)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "figs_revision" / "fig_combined_workflow.png"
FILL, EDGE, TEXT = "#DCE9F5", "#1F3A5F", "#111111"
ARROW = "#1F5A85"


def box(ax, x0, y0, x1, y1, title, body, fill=FILL, title_size=10.5, body_size=8.4):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc=fill, ec=EDGE, lw=1.4))
    cx = (x0 + x1) / 2
    ax.text(cx, y1 - 2.0, title, ha="center", va="top", fontsize=title_size, weight="bold", color=TEXT)
    ax.text(cx, y1 - 5.0, body, ha="center", va="top", fontsize=body_size, color=TEXT, linespacing=1.35)


def arrow(ax, p0, p1, label=None, rad=0.0, lpos=None, ha="center"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=ARROW,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        x, y = lpos if lpos else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2)
        ax.text(x, y, label, fontsize=8.3, color=ARROW, ha=ha, va="center", style="italic", linespacing=1.3)


fig, ax = plt.subplots(figsize=(11.5, 9.6))
ax.set_xlim(-16, 100)
ax.set_ylim(-1, 100)
ax.axis("off")

# --- shared steps
box(ax, 14, 86, 60, 99, "Training opponent",
    "Study 1: Evolved Champion, Surpriser, Mentor, Pacer,\nRandomizer. Study 2: Study 1's best for DQN and best\n"
    "for Q-table and PPO. Each picks its style by its own reward", body_size=8.2)
box(ax, 14, 65, 60, 78, "Train one learner: 50,000 fights",
    "Study 1: Q-table, DQN or PPO\nStudy 2: DQN with replay memory 100,000, 5,000 or 2,000\n"
    "random start 4\u201312 blocks apart", body_size=8.2)
box(ax, 66, 63, 98, 80, "Every 250 fights",
    "pause learning; fight the Original\nfighter 50 times (secondary\nmeasurement); save a copy",
    body_size=8.2)
box(ax, 14, 45, 60, 57.5, "Final test after 50,000 fights",
    "last 20 saved copies vs the Original + 4 unseen\nfighters (defensive, strafer, beginner, aggressive);\n"
    "the 4 unseen fighters give the main measurement")

arrow(ax, (37, 85.4), (37, 78.6), "practice fights", lpos=(39.5, 82), ha="left")
arrow(ax, (14, 71), (14, 92), "opponent adapts\nits style after\neach fight", rad=-0.55, lpos=(-1.5, 81.5))
arrow(ax, (60.6, 71.5), (65.4, 71.5))
arrow(ax, (82, 80.8), (60.6, 94), "Mentor only: learner's\nimprovement on a separate\nset of test fights",
      rad=0.25, lpos=(85, 91))
arrow(ax, (37, 64.4), (37, 58.1))

# --- one branch per study
box(ax, 0, 24, 42, 33, "Study 1: repeat for every combination",
    "5 opponents \u00d7 3 learners \u00d7 30 seeds")
box(ax, 0, 6, 42, 18, "Study 1 statistics", "H1: does the opponent matter, for each learner?\n"
    "H2: does the best opponent depend on the learner?")
box(ax, 56, 24, 98, 33, "Study 2: repeat for every combination",
    "3 memory sizes \u00d7 2 opponents \u00d7 60 new seeds")
box(ax, 56, 6, 98, 18, "Study 2 statistics", "H3: does a smaller memory shrink the score\n"
    "difference between DQNs trained by the 2 opponents?")

arrow(ax, (30, 44.4), (21, 33.6))
arrow(ax, (44, 44.4), (72, 33.6))
arrow(ax, (21, 23.4), (21, 18.6))
arrow(ax, (77, 23.4), (77, 18.6))
arrow(ax, (42.8, 12), (55.2, 12))
ax.text(49, 6.8, "picks 2 of\nStudy 1's\nopponents", fontsize=8.0, color=ARROW, ha="center", va="center",
        style="italic", linespacing=1.2)

ax.text(-15, 0.5, "Diagram generated with AI assistance (GitHub Copilot) using Python/matplotlib.",
        fontsize=7.5, color="#555555", style="italic")

fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("Wrote", OUT)
