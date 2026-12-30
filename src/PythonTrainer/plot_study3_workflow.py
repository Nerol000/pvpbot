"""Workflow diagram of the paper's Study 2 (project files "study3": DQN replay-memory test), drawn in
the same style as the Study 1 diagram (plot_study2_workflow.py). Descriptive only (no data).

    python plot_study3_workflow.py            # -> figs_revision/fig_study3_workflow.png (300 dpi)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "figs_revision" / "fig_study3_workflow.png"
FILL, EDGE, TEXT = "#DCE9F5", "#1F3A5F", "#111111"
NEWFILL = "#FFF4E0"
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


fig, ax = plt.subplots(figsize=(11.5, 8.6))
ax.set_xlim(-16, 100)
ax.set_ylim(1, 100)
ax.axis("off")

box(ax, 14, 87, 60, 99, "Training opponent (2 types)",
    "Evolved Champion or Mentor, exactly as in Study 1;\n"
    "each picks its fighting style using its own reward")
box(ax, 14, 65, 60, 78, "Train one DQN learner: 50,000 fights",
    "replay memory: 100,000, 5,000 or 2,000 moves\n(the only change from Study 1)\n"
    "random start 4\u201312 blocks apart", fill=NEWFILL)
box(ax, 66, 63, 98, 80, "Every 250 fights",
    "pause learning; fight the Original\nfighter 50 times (secondary\nmeasurement); save a copy",
    body_size=8.2)
box(ax, 14, 46, 60, 58.5, "Final test after 50,000 fights",
    "last 20 saved copies vs the Original + 4 unseen\nfighters (defensive, strafer, beginner, aggressive);\n"
    "the 4 unseen fighters give the main measurement")
box(ax, 14, 28, 60, 38.5, "Repeat for every combination",
    "3 memory sizes \u00d7 2 opponents \u00d7 60 new seeds\n= 360 runs", fill=NEWFILL)
box(ax, 14, 7, 60, 20, "Statistics",
    "H3: Welch\u2013James contrast, 100,000 vs 5,000 memory:\n"
    "does Evolved Champion's lead over Mentor shrink?\n2,000: exploratory trend", fill=NEWFILL)

arrow(ax, (37, 86.4), (37, 78.6), "practice fights", lpos=(39.5, 82.5), ha="left")
arrow(ax, (14, 71), (14, 93), "opponent adapts\nits style after\neach fight", rad=-0.55, lpos=(-1.5, 82))
arrow(ax, (60.6, 71.5), (65.4, 71.5))
arrow(ax, (82, 80.8), (60.6, 94), "Mentor only: learner's\nimprovement on a separate\nset of test fights",
      rad=0.25, lpos=(85, 91))
arrow(ax, (37, 64.4), (37, 59.1))
arrow(ax, (37, 45.4), (37, 39.1))
arrow(ax, (37, 27.4), (37, 20.6))

ax.text(66, 31, "Shaded orange = what differs\nfrom Study 1", fontsize=8.3, color=TEXT, va="center")
ax.text(-15, 2.2, "Diagram generated with AI assistance (GitHub Copilot) using Python/matplotlib.",
        fontsize=7.5, color="#555555", style="italic")

fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("Wrote", OUT)
