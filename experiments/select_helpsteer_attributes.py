"""Reproduce the held-out strength screen that selected Figure 5's nine attributes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import ElasticNetCV
from sklearn.preprocessing import StandardScaler

try:
    from experiments.helpsteer import FACTOR_NAMES, build_frame, load_labels
except ModuleNotFoundError:
    from helpsteer import FACTOR_NAMES, build_frame, load_labels


SCREEN_MODELS = ("weqweasdas/RM-Gemma-2B", "NCSOFT/Llama-3-OffsetBias-RM-8B")


def fit_predictions(archive_path, checkpoint, frame, targets, train, test):
    with np.load(archive_path) as data:
        if str(data["model"]) != checkpoint or len(data["embeddings"]) != len(frame):
            raise ValueError(f"Expected {checkpoint} embeddings in HelpSteer order")
        embeddings = data["embeddings"].astype(np.float32)
    delta = embeddings[:, 1] - embeddings[:, 0]
    strength = frame["strength"].to_numpy()
    fit = train & (strength != 0)
    pca = PCA(n_components=128, svd_solver="randomized", random_state=42)
    pca.fit(delta[fit] * np.where(strength[fit] > 0, 1.0, -1.0)[:, None])
    scores = delta @ pca.components_.T
    scaler = StandardScaler().fit(scores[train])
    x_train, x_test = scaler.transform(scores[train]), scaler.transform(scores[test])
    predicted = np.empty_like(targets[test])
    for i in range(len(FACTOR_NAMES)):
        probe = ElasticNetCV(
            l1_ratio=[0.1, 0.5, 0.9], alphas=np.logspace(-3, 0.5, 24),
            cv=5, max_iter=10_000, n_jobs=-1, random_state=42,
        ).fit(x_train, targets[train, i])
        predicted[:, i] = probe.predict(x_test)
    return predicted


def selected_attributes(gold, predictions):
    selected = []
    for i, name in enumerate(FACTOR_NAMES):
        nonzero = gold[:, i] != 0
        for values in predictions:
            rho = spearmanr(gold[:, i], values[:, i]).statistic
            accuracy = np.mean(np.sign(values[nonzero, i]) == np.sign(gold[nonzero, i]))
            if not (rho >= 0.20 and accuracy >= 0.65):
                break
        else:
            selected.append(name)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score", help="Apply the original rule to archived predictions")
    score.add_argument("predictions", type=Path)
    fit = commands.add_parser("fit", help="Rebuild predictions from the two original screening checkpoints")
    fit.add_argument("--gemma", type=Path, required=True)
    fit.add_argument("--llama", type=Path, required=True)
    fit.add_argument("--labels", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "fit":
        frame, _, _ = build_frame()
        targets, available = load_labels(args.labels, len(frame))
        train, test = [(frame["split"].to_numpy() == split) & available for split in ("train", "val")]
        predictions = [fit_predictions(path, model, frame, targets, train, test)
                       for path, model in zip((args.gemma, args.llama), SCREEN_MODELS, strict=True)]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output, gold=targets[test], indices=np.flatnonzero(test),
                            names=FACTOR_NAMES, models=SCREEN_MODELS, gemma=predictions[0], llama=predictions[1])
        gold = targets[test]
    else:
        with np.load(args.predictions) as data:
            np.testing.assert_array_equal(data["names"], FACTOR_NAMES)
            np.testing.assert_array_equal(data["models"], SCREEN_MODELS)
            gold = data["gold"]
            predictions = [data["gemma"], data["llama"]]
    print(json.dumps(selected_attributes(gold, predictions), indent=2))


if __name__ == "__main__":
    main()
