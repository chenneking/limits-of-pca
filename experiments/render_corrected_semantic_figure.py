"""Render the revised Figure 5 from held-out predictions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from experiments.run_semantic_identification_controls import metrics
except ModuleNotFoundError:
    from run_semantic_identification_controls import metrics


ROOT = Path(__file__).resolve().parents[1]
RUN = Path("attribute-prediction/pca-128")
MODELS = {
    "gemma": "Ray2333/Gemma-2B-rewardmodel-baseline",
    "llama": "Ray2333/GRM-Llama3-8B-rewardmodel-ft",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
}


def figure_values(artifacts):
    historical = artifacts / "attribute-prediction/baselines"
    run = artifacts / RUN
    provenance = json.loads((artifacts / "provenance/inputs.json").read_text())
    for model, checkpoint in MODELS.items():
        if provenance["models"][model]["model"] != checkpoint:
            raise ValueError(f"Unexpected checkpoint for {model}")

    with (
        np.load(historical / "semantic_predictions.npz") as old,
        np.load(run / "semantic_predictions.npz") as revised,
    ):
        for key in ("validation_indices", "gold"):
            np.testing.assert_array_equal(old[key], revised[key])
        sources = [
            ("BGE", old["sentence_bge_large"]),
            ("TF-IDF", old["tfidf_svd512"]),
            ("Style", old["surface_style"]),
            ("Generic Qwen", revised["qwen_preferred"]),
            ("Gemma DRM", revised["gemma_preferred"]),
            ("Llama DRM", revised["llama_preferred"]),
        ]
        return {name: metrics(revised["gold"], pred)["macro_validated"] for name, pred in sources}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/naacl-audit")
    args = parser.parse_args()
    values = figure_values(args.artifacts)
    fig, ax = plt.subplots(figsize=(4.7, 3.5), layout="constrained")
    bars = ax.barh(list(values), list(values.values()), height=0.64,
                   color=["#C6A13B"] * 3 + ["#3C8D7D", "#315A7D", "#C96A3D"])
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    ax.set(xlim=(0, 0.55), xlabel="Mean held-out Spearman correlation")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        fig.savefig(args.output_dir / f"semantic-decoding-corrected.{suffix}", dpi=220)
    plt.close(fig)
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
