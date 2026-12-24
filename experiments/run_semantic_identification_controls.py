"""Compute the text baselines, historical checkpoint comparison, and sign controls for Figure 5."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

try:
    from experiments.helpsteer import FACTOR_NAMES, build_frame, load_labels
except ModuleNotFoundError:
    from helpsteer import FACTOR_NAMES, build_frame, load_labels


VALIDATED_FACTORS = [
    "factual_correctness",
    "instruction_following",
    "relevance",
    "completeness",
    "reasoning_quality",
    "clarity_coherence",
    "concision",
    "depth_specificity",
    "formatting",
]
ALPHAS = np.logspace(-3, 3, 13)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gemma", type=Path, required=True)
    parser.add_argument("--offset", type=Path, required=True)
    parser.add_argument("--generic", type=Path, required=True)
    parser.add_argument("--sentence", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--components", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def macro_spearman(gold: np.ndarray, prediction: np.ndarray, factor_indices: list[int]) -> float:
    values = [
        spearmanr(gold[:, index], prediction[:, index]).statistic for index in factor_indices
    ]
    return float(np.nanmean(values))


def metrics(gold: np.ndarray, prediction: np.ndarray) -> dict:
    by_factor = {
        factor: float(spearmanr(gold[:, index], prediction[:, index]).statistic)
        for index, factor in enumerate(FACTOR_NAMES)
    }
    validated = [FACTOR_NAMES.index(name) for name in VALIDATED_FACTORS]
    return {
        "macro_all": float(np.nanmean(list(by_factor.values()))),
        "macro_validated": macro_spearman(gold, prediction, validated),
        "by_factor": by_factor,
    }


def fit_ridge(
    features: np.ndarray,
    gold: np.ndarray,
    train: np.ndarray,
    validation: np.ndarray,
) -> np.ndarray:
    scaler = StandardScaler().fit(features[train])
    train_features = scaler.transform(features[train])
    validation_features = scaler.transform(features[validation])
    if train_features.shape[1] <= 512:
        model = RidgeCV(alphas=ALPHAS).fit(train_features, gold[train])
    else:
        rng = np.random.default_rng(42)
        order = rng.permutation(len(train_features))
        split = int(len(order) * 0.85)
        fit_rows, tune_rows = order[:split], order[split:]
        candidates = [0.1, 1.0, 10.0, 100.0]
        losses = []
        for alpha in candidates:
            candidate = Ridge(alpha=alpha, solver="lsqr").fit(
                train_features[fit_rows], gold[train][fit_rows]
            )
            losses.append(
                mean_squared_error(gold[train][tune_rows], candidate.predict(train_features[tune_rows]))
            )
        model = Ridge(alpha=candidates[int(np.argmin(losses))], solver="lsqr").fit(
            train_features, gold[train]
        )
    return model.predict(validation_features)


def pca_features(
    fit_rows: np.ndarray,
    all_rows: np.ndarray,
    components: int,
    seed: int,
) -> np.ndarray:
    pca = PCA(n_components=components, svd_solver="randomized", random_state=seed)
    pca.fit(fit_rows)
    return all_rows @ pca.components_.T


def tfidf_features(frame, train: np.ndarray, seed: int) -> np.ndarray:
    vectorizer = TfidfVectorizer(
        min_df=3,
        max_features=50_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        strip_accents="unicode",
    )
    train_text = np.concatenate(
        [frame.loc[train, "response_1"].to_numpy(), frame.loc[train, "response_2"].to_numpy()]
    )
    vectorizer.fit(train_text)
    first = vectorizer.transform(frame["response_1"])
    second = vectorizer.transform(frame["response_2"])
    delta = second - first
    svd = TruncatedSVD(n_components=512, random_state=seed)
    svd.fit(delta[train])
    return svd.transform(delta)


SCREEN_CHECKPOINTS = {"gemma": "weqweasdas/RM-Gemma-2B", "llama": "NCSOFT/Llama-3-OffsetBias-RM-8B"}
QWEN = "Qwen/Qwen2.5-7B-Instruct"
BGE = "BAAI/bge-large-en-v1.5"


def checked_delta(path, model, row_count):
    with np.load(path) as data:
        if str(data["model"]) != model or data["embeddings"].shape[:2] != (row_count, 2):
            raise ValueError(f"Expected {model} embeddings in HelpSteer order at {path}")
        embeddings = data["embeddings"].astype(np.float32)
    return embeddings[:, 1] - embeddings[:, 0]


def model_predictions(delta, model, targets, strength, train, test, components, seed):
    fit = train & (strength != 0)
    oriented = np.where(strength[fit] > 0, 1., -1.)
    fit_deltas = {"preferred_oriented_pca": delta[fit] * oriented[:, None]}
    if model != "qwen":
        rng = np.random.default_rng(seed)
        random_signs = rng.choice([-1., 1.], size=fit.sum())
        fit_deltas["unoriented_pca"] = delta[fit]
        fit_deltas["random_sign_pca"] = delta[fit] * random_signs[:, None]
    predictions = {}
    for orientation, rows in fit_deltas.items():
        features = pca_features(rows, delta, components, seed)
        prediction = fit_ridge(features, targets, train, test)
        label = {"llama": "rm_offsetbias", "gemma": "rm_gemma", "qwen": "generic_qwen"}[model]
        predictions[f"{label}/{orientation}"] = prediction
    return predictions


def main():
    args = parse_args()
    frame, style, _ = build_frame()
    targets, available = load_labels(args.labels, len(frame))
    train, test = [(frame["split"].to_numpy() == split) & available for split in ("train", "val")]
    predictions = {}
    for name, path in [("gemma", args.gemma), ("llama", args.offset), ("qwen", args.generic)]:
        model = QWEN if name == "qwen" else SCREEN_CHECKPOINTS[name]
        delta = checked_delta(path, model, len(frame))
        predictions.update(model_predictions(delta, name, targets, frame["strength"].to_numpy(),
                                             train, test, args.components, args.seed))
    for name, features in (
        ("surface_style", style),
        ("tfidf_svd512", tfidf_features(frame, train, args.seed)),
        ("sentence_bge_large", checked_delta(args.sentence, BGE, len(frame))),
    ):
        predictions[name] = fit_ridge(features, targets, train, test)

    methods = {name: metrics(targets[test], pred) for name, pred in predictions.items()}
    results = {"components": args.components, "methods": methods, "train_rows": int(train.sum()),
               "test_rows": int(test.sum())}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "semantic_controls.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(args.output_dir / "semantic_predictions.npz", gold=targets[test],
                        validation_indices=np.flatnonzero(test),
                        **{name.replace("/", "_"): pred for name, pred in predictions.items()})
    print(json.dumps({name: value["macro_validated"] for name, value in methods.items()}, indent=2))


if __name__ == "__main__":
    main()
