import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

conditions = [
    "GPT-2\ndraft",
    "MDLM-only\n(tau=1.0)",
    "$\\bf{GPT}$-$\\bf{2 + MDLM}$\n$\\bf{hybrid\\ (50\\ steps)}$",
]
scores = [25.6, 23.5, 28.8]
colors = ["#4C72B0", "#DD8452", "#55A868"]
hatches = ["", "//", ""]

fig, ax = plt.subplots(figsize=(5.5, 4.5))

bars = ax.bar(conditions, scores, color=colors, hatch=hatches,
              edgecolor="white", linewidth=0.8, width=0.45, zorder=3)

for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
            f"{score:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")


ax.set_ylim(20, 32)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_title("HellaSwag Accuracy\n(GPT-2 scorer)", fontsize=12)
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("plots/hellaswag_results.pdf", dpi=300, bbox_inches="tight")
plt.savefig("plots/hellaswag_results.png", dpi=300, bbox_inches="tight")
print("Saved plots/hellaswag_results.pdf and plots/hellaswag_results.png")
