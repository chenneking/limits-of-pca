"""Render the Opus spillover matrices on the frozen Sonnet test prompts."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from experiments.compare_intervention_generators import load_jsonl, spillover_matrix
    from experiments.render_preference_bases_paper_figures import render_spillover
except ModuleNotFoundError:
    from compare_intervention_generators import load_jsonl, spillover_matrix
    from render_preference_bases_paper_figures import render_spillover


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/naacl-audit")
    args = parser.parse_args()
    sonnet_dir = args.artifacts / "targeted-edits/sonnet"
    opus_dir = args.artifacts / "targeted-edits/opus"
    sonnet = load_jsonl(args.artifacts.parent / "generated/sonnet-rewrites.jsonl")
    opus = load_jsonl(args.artifacts.parent / "generated/opus-rewrites.jsonl")
    with (
        np.load(sonnet_dir / "intervention_predictions.npz") as reference,
        np.load(opus_dir / "intervention_predictions.npz") as predictions,
    ):
        by_id = {row["request_id"]: index for index, row in enumerate(sonnet)}
        if len(by_id) != len(sonnet):
            raise ValueError("Duplicate Sonnet request ID")
        indices = np.array([by_id[row["request_id"]] for row in opus])
        if len(np.unique(indices)) != len(opus):
            raise ValueError("Duplicate Opus request ID")
        for key in ("prompts", "factors", "expected"):
            np.testing.assert_array_equal(reference[key][indices], predictions[key])
        mask = reference["test"][indices]
        if mask.sum() != reference["test"].sum():
            raise ValueError("Missing Opus prediction for a frozen Sonnet test example")
        matrices = [
            spillover_matrix(predictions[key], mask, predictions["factors"], predictions["expected"])
            for key in ("gemma", "offsetbias")
        ]
    figure = render_spillover(matrices)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(args.output_dir / f"opus-spillover-matched.{suffix}", dpi=220)
    plt.close(figure)


if __name__ == "__main__":
    main()
