"""Measure recovery of known simulated factors under different correlations and variances."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import sys
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


PROFILES = {
    "equal": [1., 1., 1., 1., 1.],
    "mild": [1.8, 1.4, 1.15, 1., .9],
    "separated": [4., 2.5, 1.5, .8, .4],
    "tied_pair": [1., 1., .6, .4, .2],
    "near_tied_pair": [1.05, 1., .6, .4, .2],
}
DISTRIBUTIONS = ["gaussian", "laplace", "uniform"]
CORRELATIONS = [-.6, 0., .1, .3, .6, .9]


def covariance_for(variances, rho):
    """Only factors 0 and 1 are correlated; remaining coordinates are independent."""
    if abs(rho) >= 1:
        raise ValueError("The protocol requires a nonsingular factor covariance.")
    variances = np.asarray(variances, dtype=float)
    covariance = np.diag(variances)
    covariance[0, 1] = covariance[1, 0] = rho * np.sqrt(variances[0] * variances[1])
    return covariance


def symmetric_root(covariance):
    values, vectors = np.linalg.eigh(covariance)
    if np.min(values) <= 0:
        raise ValueError("Factor covariance must be positive definite.")
    return (vectors * np.sqrt(values)) @ vectors.T


def population_angle(variances, rho):
    """Unsigned population angle in the first-two-factor plane, modulo axis sign."""
    v1, v2 = variances[:2]
    if v1 == v2 and rho == 0:
        return None  # no unique leading axis in this plane
    return float(np.degrees(.5 * np.arctan2(2 * rho * np.sqrt(v1 * v2), v1 - v2)))


def stream(seed, component):
    return np.random.default_rng(np.random.SeedSequence([seed, component, 20260920]))


def sample_innovations(distribution, samples, seed):
    rng = stream(seed, 1)
    shape = (samples, 5)
    if distribution == "gaussian":
        return rng.standard_normal(shape)
    if distribution == "laplace":
        return rng.laplace(scale=1 / np.sqrt(2), size=shape)
    if distribution == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), size=shape)
    raise ValueError(distribution)


def pca_from_covariance(covariance, count=5):
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    return vectors[:, order[:count]].T, values[order]


def recovery(estimated, truth):
    estimated = estimated / np.linalg.norm(estimated, axis=1, keepdims=True)
    truth = truth / np.linalg.norm(truth, axis=1, keepdims=True)
    similarity = np.abs(estimated @ truth.T)
    rows, columns = linear_sum_assignment(-similarity)
    matched = np.zeros(len(truth))
    matched[columns] = similarity[rows, columns]
    estimate_q = np.linalg.qr(estimated.T)[0]
    truth_q = np.linalg.qr(truth.T)[0]
    singular = np.linalg.svd(estimate_q.T @ truth_q, compute_uv=False)
    return {
        "axis": float(matched.mean()),
        "pair_axis": float(matched[:2].mean()),
        "subspace": float(singular.mean()),
        "min_subspace": float(singular.min()),
    }


def simulate(task):
    config, profile, rho, distribution, seed = task
    with threadpool_limits(limits=1):
        n, dimension = config["samples"], config["dimension"]
        mixing = np.linalg.qr(stream(seed, 0).standard_normal((dimension, 5)))[0][:, :5]
        sigma = covariance_for(PROFILES[profile], rho)
        latent = sample_innovations(distribution, n, seed) @ symmetric_root(sigma).T
        difference = latent @ mixing.T + config["noise"] * stream(seed, 2).standard_normal((n, dimension))
        preference_weight = stream(seed, 3).standard_normal(5)
        preferred_sign = np.where(latent @ preference_weight >= 0, 1., -1.)
        random_sign = stream(seed, 4).choice([-1., 1.], n)
        moment = difference.T @ difference / n
        means = {
            "unsigned": difference.mean(0),
            "preferred": (difference * preferred_sign[:, None]).mean(0),
            "random_sign": (difference * random_sign[:, None]).mean(0),
        }
        covariances = {name: moment - np.outer(mean, mean) for name, mean in means.items()}
        bases = {}
        row = {"profile": profile, "rho": rho, "distribution": distribution, "seed": seed}
        for name, covariance in covariances.items():
            bases[name], eigenvalues = pca_from_covariance(covariance)
            row.update({f"{name}_{key}": value for key, value in recovery(bases[name], mixing.T).items()})
            row[f"{name}_fifth_sixth_gap"] = float(eigenvalues[4] - eigenvalues[5])
        for name in ["preferred", "random_sign"]:
            row[f"{name}_unsigned_subspace"] = recovery(bases[name], bases["unsigned"])["subspace"]
            row[f"{name}_unsigned_axis"] = recovery(bases[name], bases["unsigned"])["axis"]
            row[f"{name}_covariance_relative_change"] = float(
                np.linalg.norm(covariances[name] - covariances["unsigned"], "fro")
                / np.linalg.norm(covariances["unsigned"], "fro")
            )
        labeled = stream(seed, 5).choice(n, config["supervision"], replace=False)
        supervised = Ridge(alpha=1.).fit(difference[labeled], latent[labeled]).coef_
        interventions = mixing.T + config["noise"] * stream(seed, 6).standard_normal(
            (5, config["supervision"], dimension)
        ).mean(axis=1)
        for name, estimate in [("supervised", supervised), ("intervention", interventions)]:
            row.update({f"{name}_{key}": value for key, value in recovery(estimate, mixing.T).items()})
        row["empirical_rho"] = float(np.corrcoef(latent[:, :2].T)[0, 1])
        row["latent_covariance_relative_error"] = float(
            np.linalg.norm(np.cov(latent, rowvar=False, bias=True) - sigma, "fro") / np.linalg.norm(sigma, "fro")
        )
        randomized = difference * random_sign[:, None]
        row["second_moment_sign_error"] = float(np.max(np.abs(randomized.T @ randomized / n - moment)))
        direct_covariance = np.cov(randomized, rowvar=False, bias=True)
        row["centering_identity_error"] = float(np.max(np.abs(direct_covariance - covariances["random_sign"])))
        return row


def summary(rows):
    groups = {}
    for row in rows:
        key = (row["profile"], row["rho"], row["distribution"])
        groups.setdefault(key, []).append(row)
    output = []
    for (profile, rho, distribution), group in groups.items():
        result = {"profile": profile, "rho": rho, "distribution": distribution, "seeds": len(group),
                  "population_unsigned_pair_angle_degrees": population_angle(PROFILES[profile], rho)}
        for name in group[0]:
            if name in ["profile", "rho", "distribution", "seed"]:
                continue
            values = np.array([row[name] for row in group])
            result[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1)),
                            "mcse": float(values.std(ddof=1) / np.sqrt(len(values)))}
        output.append(result)
    return output


def paired_changes(rows):
    baseline = {(r["profile"], r["distribution"], r["seed"]): r for r in rows if r["rho"] == 0}
    differences = []
    for row in rows:
        if row["rho"] == 0:
            continue
        base = baseline[(row["profile"], row["distribution"], row["seed"])]
        change = {key: row[key] for key in ["profile", "rho", "distribution", "seed"]}
        for name in ["unsigned", "preferred", "random_sign", "supervised", "intervention"]:
            for metric in ["axis", "pair_axis", "subspace"]:
                key = f"{name}_{metric}"
                change[key] = row[key] - base[key]
        differences.append(change)
    return summary(differences)


def historical_reproduction(expected_path, config):
    # Import the unmodified source; no plot is created and historical outputs stay untouched.
    try:
        from experiments.run_identifiability_synthetic import simulate as old_simulate, summarize
    except ModuleNotFoundError:
        from run_identifiability_synthetic import simulate as old_simulate, summarize
    expected = json.loads(expected_path.read_text())
    args = argparse.Namespace(**{key: expected["config"][key] for key in
                                ["samples", "dimension", "supervision", "noise"]})
    with threadpool_limits(limits=1):
        rows = [old_simulate(args, profile, seed) for profile in ["equal", "mild", "separated"]
                for seed in range(expected["config"]["seeds"])]
    actual = summarize(rows)
    errors = {f"{profile}/{metric}/{stat}": abs(value - expected["summary"][profile][metric][stat])
              for profile, metrics in actual.items() for metric, stats in metrics.items()
              for stat, value in stats.items()}
    maximum = max(errors.values())
    return {"summary": actual, "max_absolute_summary_error": maximum, "passed": maximum < 1e-7,
            "reference_sha256": hashlib.sha256(expected_path.read_bytes()).hexdigest(),
            "reference": str(expected_path), "comparison_tolerance": 1e-7}


def spectrum_diagnostics(config):
    spectra = []
    for profile, variances in config["profiles"].items():
        v1, v2 = variances[:2]
        for rho in config["correlations"]:
            gap = np.sqrt((v1 - v2) ** 2 + 4 * rho * rho * v1 * v2)
            block_eigenvalues = [(v1 + v2 - gap) / 2, (v1 + v2 + gap) / 2]
            distance = min(abs(a - b) for a in block_eigenvalues for b in variances[2:])
            spectra.append({"profile": profile, "rho": rho, "pair_eigenvalues": block_eigenvalues,
                            "other_eigenvalues": variances[2:], "nearest_pair_other_gap": distance})
    return spectra


def write_report(results, path):
    cells = results["summary"]
    lookup = {(c["profile"], c["rho"], c["distribution"]): c for c in cells}
    lines = ["# Correlated-factor synthetic extension", "",
             "This simulation evaluates coordinate recovery with known factors.", "",
             "## Design", "",
             "Five known orthonormal factor directions in 64 dimensions; 5,000 observations, Gaussian observation-noise SD 0.25, and 20 seeds per condition. Only the first two factors are correlated. Three innovation families share the same specified population covariance; non-Gaussian correlated factors are linear mixtures of independent Laplace or uniform innovations, not independent factors at nonzero correlation.", "",
             "Original equal/mild/separated variance profiles plus tied-pair [1,1,.6,.4,.2] and near-tied-pair [1.05,1,.6,.4,.2]. Correlations: -.6, 0, .1, .3, .6, .9. All settings fixed before the main run. Results are mean ± sample SD across seeds; MCSE and paired correlation-minus-zero changes are retained in JSON. These are Monte Carlo summaries, not uncertainty over real models or datasets.", "",
             "Unsigned, preferred-oriented, and random-sign centered PCA retain five dimensions. Axis recovery uses optimal one-to-one, sign-invariant cosine matching to known directions. Pair-axis recovery reports the first two truth directions under that matching. Subspace recovery is the mean principal-angle cosine with the full true five-dimensional span.", "",
             "Supervision exposes all five latent values for 25 observations and fits Ridge on raw 64-dimensional differences. Ideal interventions supply 25 noisy unit changes per factor (125 total), holding all others fixed by construction. These conditions provide different information budgets. The intervention direction is identical across correlation conditions by construction.", "",
             "## Correlation and near-equal variances", "",
             "Gaussian innovations, near-tied first-two-factor variances. The analytical angle applies to unsigned population covariance only; preference signing has an additional mean correction.", "",
             "| Correlation | Population angle | Unsigned pair-axis | Preferred pair-axis | Unsigned subspace | Preferred subspace |",
             "|---|---|---|---|---|---|"]
    for rho in CORRELATIONS:
        cell = lookup[("near_tied_pair", rho, "gaussian")]
        metrics = [cell[name] for name in ["unsigned_pair_axis", "preferred_pair_axis", "unsigned_subspace", "preferred_subspace"]]
        lines.append(f"| {rho:g} | {cell['population_unsigned_pair_angle_degrees']:.2f}° | " +
                     " | ".join(f"{m['mean']:.4f} ± {m['std']:.4f}" for m in metrics) + " |")
    lines += ["", "## Distribution comparison", "", "Near-tied pair; compare correlation 0 and .6 under matched population covariances.", "",
              "| Innovations | Correlation | Unsigned pair-axis | Preferred pair-axis | Supervised pair-axis | Intervention pair-axis |",
              "|---|---|---|---|---|---|"]
    for distribution in DISTRIBUTIONS:
        for rho in [0., .6]:
            cell = lookup[("near_tied_pair", rho, distribution)]
            lines.append(f"| {distribution} | {rho:g} | " + " | ".join(
                f"{cell[name]['mean']:.4f} ± {cell[name]['std']:.4f}" for name in
                ["unsigned_pair_axis", "preferred_pair_axis", "supervised_pair_axis", "intervention_pair_axis"]) + " |")
    lines += ["", "## All-condition summary", "",
              "| Profile | Innovations | Correlation | Unsigned axes | Preferred axes | Random-sign axes | Supervised axes | Intervention axes | Unsigned subspace | Preferred subspace |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for cell in cells:
        lines.append(f"| {cell['profile']} | {cell['distribution']} | {cell['rho']:g} | " + " | ".join(
            f"{cell[name]['mean']:.4f}" for name in ["unsigned_axis", "preferred_axis", "random_sign_axis",
            "supervised_axis", "intervention_axis", "unsigned_subspace", "preferred_subspace"]) + " |")
    lines += ["", "## Validation and interpretation boundaries", "",
              f"- Historical reproduction passed: {results['historical_reproduction']['passed']}; maximum summary error {results['historical_reproduction']['max_absolute_summary_error']:.3g}.",
              f"- Maximum uncentered sign-invariance error: {max(r['second_moment_sign_error'] for r in results['rows']):.3g}.",
              f"- Maximum centering-identity error: {max(r['centering_identity_error'] for r in results['rows']):.3g}.",
              "- Equal variance with zero correlation is a population degeneracy: finite-sample axes are arbitrary within the tied eigenspace. An arbitrary population eigenbasis is not a semantic ground truth.",
              "- Different distributions share covariance, but not their full distributions. Covariance-level ambiguity is not a theorem ruling out recovery by higher-order/nonlinear methods.",
              "- Ideal interventions are simulated known-factor changes; their success does not validate real generated rewrites.",
              "- Only one correlated pair and orthonormal mixing are tested. No claim covers all correlation structures, real attribute definitions, architectures, or nonlinear representations.",
              "- Mean corrections can change axes even where subspace overlap remains high. Low rank alone does not imply small magnitude.", ""]
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-reference", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--supervision", type=int, default=25)
    parser.add_argument("--noise", type=float, default=.25)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.seeds < 2 or args.dimension < 6 or args.samples < args.supervision:
        parser.error("Require >=2 seeds, dimension >=6, and samples >=supervision.")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.json").exists():
        raise FileExistsError("Use a new output directory; prior run manifests are immutable.")
    config = {key: value for key, value in vars(args).items() if not isinstance(value, Path)}
    config.update(profiles=PROFILES, correlations=CORRELATIONS, distributions=DISTRIBUTIONS)
    sources = [Path(__file__), Path(__file__).with_name("run_identifiability_synthetic.py"),
               args.historical_reference]
    manifest = {"started_at": datetime.now(timezone.utc).isoformat(), "hostname": socket.gethostname(),
                "python": sys.version, "platform": platform.platform(), "argv": sys.argv, "config": config,
                "environment": {key: os.environ.get(key) for key in ["CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]},
                "packages": {name: importlib.metadata.version(name) for name in ["numpy", "scipy", "scikit-learn", "threadpoolctl"]},
                "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    started = time.perf_counter()
    print("Validating historical reproduction...", flush=True)
    reproduction = historical_reproduction(args.historical_reference, config)
    (args.output / "historical_reproduction.json").write_text(json.dumps(reproduction, indent=2))
    if not reproduction["passed"]:
        raise RuntimeError("Historical reproduction differs: inspect before running extension.")
    tasks = [(config, profile, rho, distribution, seed) for profile in PROFILES
             for distribution in DISTRIBUTIONS for rho in CORRELATIONS for seed in range(args.seeds)]
    print(f"Historical reproduction passed. Running {len(tasks)} trials with {args.workers} workers.", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor, (args.output / "trials.jsonl").open("w") as log:
        for row in executor.map(simulate, tasks, chunksize=5):
            rows.append(row)
            log.write(json.dumps(row) + "\n")
            if len(rows) % 100 == 0:
                log.flush()
                print(f"Completed {len(rows)}/{len(tasks)}; elapsed {time.perf_counter() - started:.1f}s", flush=True)
    results = {"config": config, "historical_reproduction": reproduction, "summary": summary(rows),
               "paired_changes_from_zero_correlation": paired_changes(rows), "rows": rows,
               "elapsed_seconds": time.perf_counter() - started, "completed_at": datetime.now(timezone.utc).isoformat()}
    (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    with (args.output / "trials.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "spectrum_diagnostics.json").write_text(json.dumps(spectrum_diagnostics(config), indent=2))
    write_report(results, args.output / "RESULTS.md")
    print(f"Complete: {len(rows)} trials in {results['elapsed_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
