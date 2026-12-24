from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "artifacts" / "attribute-prediction/baselines" / "semantic_controls.json"
OUTPUT = ROOT / "output" / "figures" / "semantic-decoding.pdf"

BLUE = "#315A7D"
TERRACOTTA = "#C96A3D"
TEAL = "#3C8D7D"
GOLD = "#C6A13B"


def main() -> None:
    results = json.loads(INPUT.read_text(encoding="utf-8"))["methods"]
    methods = [
        ("BGE", "sentence_bge_large", GOLD),
        ("TF-IDF", "tfidf_svd512", GOLD),
        ("Style", "surface_style", GOLD),
        ("Generic Qwen", "generic_qwen/preferred_oriented_pca", TEAL),
        ("Gemma DRM", "rm_gemma/preferred_oriented_pca", BLUE),
        ("Llama DRM", "rm_offsetbias/preferred_oriented_pca", TERRACOTTA),
    ]
    labels = [label for label, _, _ in methods]
    values = [results[key]["macro_validated"] for _, key, _ in methods]
    colors = [color for _, _, color in methods]

    figure, axis = plt.subplots(figsize=(4.7, 3.5))
    bars = axis.barh(labels, values, color=colors, height=0.68)
    for bar, value in zip(bars, values):
        axis.text(
            value + 0.009,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )

    axis.set_xlim(0, 0.55)
    axis.set_xlabel("Mean held-out Spearman correlation", fontsize=11)
    axis.tick_params(axis="both", labelsize=10)
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(OUTPUT, bbox_inches="tight", facecolor="white")
    plt.close(figure)


if __name__ == "__main__":
    main()
