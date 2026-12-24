"""Paired prompt bootstrap for the checkpoint, preference-sign, and single-component comparisons."""

import argparse
from pathlib import Path

import numpy as np

try:
    from experiments.helpsteer import FACTOR_NAMES
    from experiments.run_basis_controls import correlations, write_json
    from experiments.run_semantic_identification_controls import VALIDATED_FACTORS
except ModuleNotFoundError:
    from helpsteer import FACTOR_NAMES
    from run_basis_controls import correlations, write_json
    from run_semantic_identification_controls import VALIDATED_FACTORS


def paired_comparisons(predictions):
    gold = predictions["gold"]
    nine = [FACTOR_NAMES.index(name) for name in VALIDATED_FACTORS]
    unique, inverse = np.unique(predictions["prompt_groups"], return_inverse=True)
    groups = [np.flatnonzero(inverse == i) for i in range(len(unique))]
    comparisons = {}
    for model in ["gemma", "llama"]:
        for baseline in ["qwen_preferred", f"{model}_single", f"{model}_unoriented", f"{model}_random_sign"]:
            first, second = predictions[f"{model}_preferred"], predictions[baseline]
            point = np.diag(correlations(first, gold)) - np.diag(correlations(second, gold))
            rng = np.random.default_rng(42)
            bootstrap = []
            for _ in range(1000):
                indices = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                diff = np.diag(correlations(first[indices], gold[indices])) - np.diag(correlations(second[indices], gold[indices]))
                bootstrap.append([diff.mean(), diff[nine].mean()])
            comparisons[f"{model}_preferred_minus_{baseline}"] = {
                "macro_all": float(point.mean()), "macro_nine": float(point[nine].mean()),
                "ci95_all_and_nine": np.quantile(bootstrap, [.025, .975], axis=0).T.tolist()}
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    with np.load(args.predictions) as predictions:
        write_json(args.output, paired_comparisons(dict(predictions)))


if __name__ == "__main__":
    main()
