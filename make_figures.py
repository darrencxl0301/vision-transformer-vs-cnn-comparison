"""Regenerate the README charts.

All numbers are copied from the README tables, which in turn come from the
outputs of twelve_category_model_comparison.ipynb. Nothing here is re-measured.

Run:  python3 make_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HYBRID = "#257de0"
RESNET = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
})


def grouped_hbar(labels, hybrid, resnet, title, subtitle, fname, fmt, highlight=None):
    n = len(labels)
    y = np.arange(n)[::-1]
    h = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 0.42 * n + 2.0), dpi=160)
    ax.barh(y + h / 2 + 0.02, hybrid, height=h, color=HYBRID, label="Hybrid ResNet50+ViT", zorder=3)
    ax.barh(y - h / 2 - 0.02, resnet, height=h, color=RESNET, label="ResNet18", zorder=3)
    for yy, a, b in zip(y, hybrid, resnet):
        ax.text(a + 1, yy + h / 2 + 0.02, fmt(a), va="center", fontsize=8, color=INK)
        ax.text(b + 1, yy - h / 2 - 0.02, fmt(b), va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    if highlight is not None:
        for t in ax.get_yticklabels():
            if t.get_text() == highlight:
                t.set_fontweight("bold")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Softmax probability (%)")
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.tick_params(length=0)
    fig.text(0.01, 0.975, title, fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(0.01, 0.935, subtitle, fontsize=8.5, color=MUTED, va="top")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(fname, facecolor="white")
    plt.close(fig)


samples = ["Bees", "Ants", "Dog", "Automobile", "Bird", "Cat", "Deer", "Frog",
           "Horse", "Ship", "Truck", "Airplane"]
samples_h = [24.6, 57.8, 98.9, 98.7, 85.8, 98.8, 97.7, 99.8, 99.8, 98.1, 99.4, 98.6]
samples_r = [93.7, 81.1, 97.8, 96.9, 99.6, 99.6, 100, 100, 100, 100, 100, 98.9]
grouped_hbar(
    samples, samples_h, samples_r,
    "Confidence on the predicted class, one sample image per class",
    "Softmax confidence, NOT accuracy. n = 1 image per class. Values from the README table.",
    "assets/fig_sample_confidence.png", lambda v: f"{v:g}%",
)

classes = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse",
           "ship", "truck", "ants", "bees"]
bee_h = [1.77, 1.66, 5.40, 19.42, 4.40, 7.28, 9.13, 5.31, 3.40, 2.38, 15.24, 24.60]
bee_r = [0.00, 0.04, 0.06, 0.07, 0.19, 0.14, 0.06, 0.05, 0.01, 0.01, 5.69, 93.67]
grouped_hbar(
    classes, bee_h, bee_r,
    "Worked example: 12-class probabilities for one bee image",
    "Same input image, both models. Hybrid spreads probability mass; ResNet18 is sharply peaked.",
    "assets/fig_bee_distribution.png", lambda v: f"{v:.2f}%", highlight="bees",
)
print("ok")
