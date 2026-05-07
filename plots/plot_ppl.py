import matplotlib.pyplot as plt

conditions = [
    "GPT-2\ndraft",
    "$\\bf{GPT}$-$\\bf{2 + MDLM}$\n$\\bf{hybrid\\ (50\\ steps)}$",
]
scores = [36.79, 33.89]
colors = ["#4C72B0", "#55A868"]

fig, ax = plt.subplots(figsize=(5, 4.5))

bars = ax.bar(conditions, scores, color=colors, edgecolor="white",
              linewidth=0.8, width=0.45, zorder=3)

for bar, score in zip(bars, scores):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
            f"{score:.2f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

ax.set_ylim(30, 40)
ax.set_ylabel("Perplexity (lower is better)", fontsize=12)
ax.set_title("WikiText-103 Perplexity\n(scored by GPT-Neo-125M)", fontsize=12)
ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("plots/ppl_results.pdf", dpi=300, bbox_inches="tight")
plt.savefig("plots/ppl_results.png", dpi=300, bbox_inches="tight")
print("Saved plots/ppl_results.pdf and plots/ppl_results.png")
