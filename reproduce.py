"""Rebuild the nine paper figures from the companion artifact repository."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from experiments import render_preference_bases_paper_figures as paper
from experiments import render_semantic_decoding_figure as submitted
from experiments.run_adaptation_subspace_controls import render as render_controls


def run(name, *args):
    script = Path(__file__).resolve().parent / "experiments" / f"{name}.py"
    subprocess.run([sys.executable, str(script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Root of the artifact repository")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", choices=["submitted", "corrected"], default="corrected")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    artifacts = bundle / "artifacts"
    output = args.output.resolve() / args.version
    output.mkdir(parents=True, exist_ok=True)
    sonnet = artifacts / "targeted-edits/sonnet"
    opus = artifacts / "targeted-edits/opus"
    paper.ARTIFACTS = artifacts
    paper.CHECKPOINT = artifacts / "adaptation/gemma"
    paper.OUTPUT = output
    paper.adaptation_gains()
    controls = json.loads((artifacts / "adaptation/subspace-controls/adaptation_subspace_controls.json").read_text())
    render_controls(controls, output / "adaptation-subspace-controls.pdf")
    paper.head_selection()
    paper.identifiability()
    paper.pku_supervision()
    paper.exact_interventions(sonnet / "intervention_controls.json", "exact-intervention-spillover.pdf")
    if args.version == "corrected":
        run("render_corrected_semantic_figure", "--artifacts", artifacts, "--output-dir", output)
        run("render_matched_opus_figure", "--artifacts", artifacts, "--output-dir", output)
    else:
        submitted.INPUT = artifacts / "attribute-prediction/baselines/semantic_controls.json"
        submitted.OUTPUT = output / "semantic-decoding.pdf"
        submitted.main()
        paper.exact_interventions(opus / "intervention_controls.json",
                                  "opus-intervention-spillover.pdf")
    run("compare_intervention_generators",
        "--sonnet-result", sonnet / "intervention_controls.json",
        "--opus-result", opus / "intervention_controls.json",
        "--sonnet-predictions", sonnet / "intervention_predictions.npz",
        "--opus-predictions", opus / "intervention_predictions.npz",
        "--sonnet-rewrites", bundle / "generated/sonnet-rewrites.jsonl",
        "--opus-metadata", bundle / "generated/opus-rewrites.jsonl",
        "--threshold-summary", artifacts / "targeted-edits/threshold_sensitivity.json",
        "--output-json", output / "generator-comparison.json",
        "--output-plot", output / "intervention-generator-robustness.pdf")


if __name__ == "__main__":
    main()
