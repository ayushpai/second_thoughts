import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

conditions = [
    "GPT-2\ndraft",
    "MDLM-only\n50 steps",
    "MDLM-only\n200 steps",
    "$\\bf{GPT}$-$\\bf{2 + MDLM}$\n$\\bf{hybrid\\ (50\\ steps)}$",
]
scores = [0.8506, 0.8105, 0.8369, 0.9085]
colors = ["#4C72B0", "#DD8452", "#DD8452", "#55A868"]
hatches = ["", "//", "//", ""]

fig, ax = plt.subplots(figsize=(7, 4.5))

bars = ax.bar(conditions, scores, color=colors, hatch=hatches,
              edgecolor="white", linewidth=0.8, width=0.55, zorder=3)

# Annotate bars
for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.003,
            f"{score:.4f}", ha="center", va="bottom", fontsize=10, fontweight="bold")


ax.set_ylim(0.75, 0.96)
ax.set_ylabel("MAUVE Score", fontsize=12)
ax.set_title("MAUVE Evaluation on Human WikiText-103", fontsize=12)
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
ax.spines[["top", "right"]].set_visible(False)


plt.tight_layout()
plt.savefig("plots/mauve_results.pdf", dpi=300, bbox_inches="tight")
plt.savefig("plots/mauve_results.png", dpi=300, bbox_inches="tight")
print("Saved plots/mauve_results.pdf and plots/mauve_results.png")
