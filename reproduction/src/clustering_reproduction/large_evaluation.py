"""Exploratory large-cohort extensions, NOT an original-data reproduction.

Prepared expression is ALREADY log/normalized. No second log, PCA, embedding,
label-driven draw, feature selection, K selection, or setting selection is used.
Probabilities and log Z are exact only WITHIN each restricted hierarchy; the
full-cohort exact partition function and retained mass are unavailable. Labels
are descriptive evaluation/display annotations, not clinical validation. Patient
resampling measures stability, NOT independent generalization or exact error.
Run with ``python -m clustering_reproduction.large_evaluation --help``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.special import xlogy
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits
import yaml

from greenberg_clustering.core import ClusterTrellis
from greenberg_clustering.partition_utils import partition_labels


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def load_prepared(prepared: Path):
    """Read safe arrays and require one unique patient per row."""
    required = {"expression", "sample_ids", "patient_ids", "labels", "feature_ids"}
    with np.load(prepared, allow_pickle=False) as archive:
        if not required <= set(archive.files):
            raise ValueError(f"missing prepared arrays: {sorted(required - set(archive.files))}")
        data = {key: archive[key] for key in required}
    x = np.asarray(data["expression"], dtype=float)
    if x.ndim != 2 or len(x) < 2 or x.shape[1] < 1 or not np.isfinite(x).all():
        raise ValueError("expression must be finite samples x features with n>=2, p>=1")
    for key in ("sample_ids", "patient_ids", "labels"):
        if data[key].shape != (len(x),) or data[key].dtype.kind != "U":
            raise ValueError(f"{key} must be a Unicode n-vector")
    for key in ("sample_ids", "patient_ids"):
        if len(set(data[key])) != len(x) or np.any(np.char.strip(data[key]) == ""):
            raise ValueError(f"{key} must be unique and nonempty (one row per patient)")
    if data["feature_ids"].shape != (x.shape[1],) or data["feature_ids"].dtype.kind != "U":
        raise ValueError("feature_ids must be a Unicode p-vector")
    data["expression"] = x
    return data


def select_features(expression, top_features=3000):
    """Descending population variance; exact ties retain original feature order."""
    x = np.asarray(expression, dtype=float)
    top_features = _integer(top_features, "top_features")
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("expression must be finite with at least two rows and one feature")
    variances = np.var(x, axis=0, ddof=0)
    if not np.isfinite(variances).all():
        raise ValueError("feature variance overflow")
    selected = np.argsort(-variances, kind="stable")[:min(top_features, x.shape[1])]
    return selected, variances


def build_kernel(expression):
    """Euclidean -> exp(-d/median offdiag) -> offdiag center/unit SD.

    Literal exp(-d) is diagnostics ONLY. A zero median or zero kernel SD is a
    declared degenerate input: raise rather than silently invent bandwidths.
    """
    x = np.asarray(expression, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("kernel requires finite samples x features, n>=2")
    distances = pdist(x, metric="euclidean")
    if not np.isfinite(distances).all():
        raise ValueError("Euclidean distance overflow")
    median = float(np.median(distances))
    literal = np.exp(-distances)
    diagnostics = {
        "distance_min": float(distances.min()), "distance_max": float(distances.max()),
        "median_offdiagonal_distance": median, "offdiagonal_pair_count": len(distances),
        "literal_kernel": "exp(-Euclidean distance); diagnostics only",
        "literal_zero_pairs": int(np.count_nonzero(literal == 0)),
        "literal_near_zero_threshold": 1e-12,
        "literal_near_zero_pairs": int(np.count_nonzero(literal < 1e-12)),
        "literal_min": float(literal.min()), "literal_max": float(literal.max()),
        "kernel": "exp(-d/median_offdiag), offdiagonal centered, population SD=1",
    }
    # Two observations necessarily have one distinct distance and no offdiag SD.
    # Preserve a documented zero-information score matrix rather than divide by 0.
    if median <= 0:
        raise ValueError("median offdiagonal distance is zero; kernel bandwidth undefined")
    kernel = np.exp(-distances / median)
    mean, sd = float(kernel.mean()), float(kernel.std(ddof=0))
    if not np.isfinite(sd) or sd <= 0:
        if len(x) != 2:
            raise ValueError("offdiagonal kernel SD is zero; score normalization undefined")
        normalized = np.zeros_like(kernel)
        diagnostics["degenerate_normalization"] = "n=2: one pair has zero SD; all scores set to zero"
    else:
        normalized = (kernel - mean) / sd
        diagnostics["degenerate_normalization"] = None
    diagnostics.update({"kernel_offdiagonal_mean_before_centering": mean,
                        "kernel_offdiagonal_sd_before_scaling": sd,
                        "score_offdiagonal_mean": float(normalized.mean()),
                        "score_offdiagonal_sd": float(normalized.std(ddof=0))})
    return squareform(normalized), squareform(distances), diagnostics


def preprocess(expression, top_features=3000):
    """Always call on the actual fit rows, including EACH resampled subset."""
    selected, variances = select_features(expression, top_features)
    x = np.asarray(expression, dtype=float)[:, selected]
    scores, distances, diagnostics = build_kernel(x)
    diagnostics.update({"n_rows": len(x), "n_features_available": len(variances),
                        "n_features_selected": len(selected),
                        "transformation": "none: input already log/normalized; no PCA/tSNE",
                        "variance_ddof": 0, "variance_ties": "original feature index order"})
    return x, scores, distances, selected, variances, diagnostics


def _fit(scores, temperature, method):
    # Lazy import allows independent helper tests before the hierarchy module lands.
    from greenberg_clustering.large import fit_hierarchy
    return fit_hierarchy(scores, temperature=temperature, method=method)


def external_metrics(assignments, pairs, truth):
    """Only supplied nonempty labels with >=2 classes enter descriptive metrics."""
    truth = np.asarray(truth)
    known = np.flatnonzero(np.char.strip(truth) != "")
    if len(known) < 2 or len(np.unique(truth[known])) < 2:
        return {"ari": None, "nmi": None, "pairwise_brier": None}
    actual = truth[known]
    upper = np.triu_indices(len(known), 1)
    target = (actual[:, None] == actual[None, :])[upper]
    return {"ari": float(adjusted_rand_score(actual, np.asarray(assignments)[known])),
            "nmi": float(normalized_mutual_info_score(actual, np.asarray(assignments)[known])),
            "pairwise_brier": float(np.mean((pairs[np.ix_(known, known)][upper] - target) ** 2))}


def pairwise_entropy(pairs):
    p = np.asarray(pairs)[np.triu_indices(len(pairs), 1)]
    return float(np.mean(-xlogy(p, p) - xlogy(1 - p, 1 - p)))


def select_baseline(expression, distances, method, *, k_min=2, k_max=15, n_init=10, seed=3353):
    """Label-free silhouette selection; smaller K breaks ties, fixed <=500 rows."""
    if method not in {"kmeans", "ward", "average"}:
        raise ValueError("unknown baseline")
    n = len(expression)
    hierarchy = linkage(expression, method=method, metric="euclidean") if method != "kmeans" else None
    candidates, best = [], None
    # Bound BLAS threads: repeated small KMeans fits otherwise oversubscribe CPUs.
    with threadpool_limits(limits=1):
        for k in range(k_min, min(k_max, n - 1) + 1):
            if method == "kmeans":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(expression)
            else:
                labels = cut_tree(hierarchy, n_clusters=[k]).ravel()
            if len(np.unique(labels)) != k:
                continue
            try:
                value = float(silhouette_score(distances, labels, metric="precomputed",
                              sample_size=min(n, 500), random_state=seed))
            except ValueError:
                # A fixed silhouette subsample may have fewer than two classes.
                continue
            if not np.isfinite(value):
                continue
            candidates.append({"k": k, "silhouette": value})
            if best is None or value > best[0]:
                best = (value, labels)
    if best is None:
        return np.zeros(n, dtype=int), None, candidates
    return best[1], best[0], candidates


def _settings(config):
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    e, inference = config.get("evaluation", {}), config.get("inference", {})
    settings = {
        "seed": _integer(config.get("seed", 3353), "seed", 0),
        "top_features": _integer(config.get("preprocessing", {}).get("top_features", 3000), "top_features"),
        "k_min": _integer(e.get("k_min", 2), "k_min", 2),
        "k_max": _integer(e.get("k_max", 15), "k_max", 2),
        "n_init": _integer(e.get("n_init", 10), "n_init"),
        "stability_repeats": _integer(e.get("stability_repeats", 10), "stability_repeats", 0),
        "exact_subset_repeats": _integer(e.get("exact_subset_repeats", 10), "exact_subset_repeats", 0),
        "exact_subset_size": _integer(e.get("exact_subset_size", 10), "exact_subset_size", 2),
        "stability_fraction": float(e.get("stability_fraction", .8)),
        "reference_temperature": float(e.get("reference_temperature", 1.)),
        "reference_method": e.get("reference_method", "average"),
        "temperatures": [float(t) for t in inference.get("temperatures", [.5, 1., 2.])],
        "methods": list(inference.get("methods", ["average", "complete"])),
    }
    if settings["k_max"] < settings["k_min"]:
        raise ValueError("k_max must be >= k_min")
    if not 0 < settings["stability_fraction"] < 1:
        raise ValueError("stability_fraction must lie in (0,1)")
    if settings["exact_subset_size"] > 10:
        raise ValueError("exact_subset_size must be <=10 (exponential inference safety guard)")
    if (not settings["methods"] or len(set(settings["methods"])) != len(settings["methods"])
            or set(settings["methods"]) - {"average", "complete"}):
        raise ValueError("methods must be unique average/complete values")
    ts = settings["temperatures"]
    if not ts or len(set(ts)) != len(ts) or any(not np.isfinite(t) or t <= 0 for t in ts):
        raise ValueError("temperatures must be distinct, positive and finite")
    if (settings["reference_temperature"] not in ts
            or settings["reference_method"] not in settings["methods"]):
        raise ValueError("reference method/temperature must be among fitted settings")
    return settings


def _key(method, temperature):
    return f"tree_{method}_T{temperature:g}"


def _validate_pairs(pairs, n):
    if (pairs.shape != (n, n) or not np.isfinite(pairs).all()
            or np.any((pairs < 0) | (pairs > 1))
            or not np.allclose(pairs, pairs.T, atol=1e-10)
            or not np.allclose(np.diag(pairs), 1, atol=1e-10)):
        raise AssertionError("invalid restricted-model pairwise marginals")


def evaluate_large(prepared: Path, config_dict: dict, dataset: str, output_dir: Path):
    """Evaluate prespecified restricted models/baselines and validate all artifacts."""
    started = time.perf_counter()
    settings, data = _settings(config_dict), load_prepared(Path(prepared))
    output_dir = Path(output_dir)
    raw, truth = data["expression"], data["labels"]
    n, seed = len(raw), settings["seed"]
    tick = time.perf_counter()
    x, scores, distances, selected, variances, diagnostics = preprocess(raw, settings["top_features"])
    preprocessing_seconds = time.perf_counter() - tick
    methods, assignments = {}, {}
    reference_key = _key(settings["reference_method"], settings["reference_temperature"])
    reference_pairs = None
    for method in settings["methods"]:
        for temperature in settings["temperatures"]:
            tick = time.perf_counter()
            model = _fit(scores, temperature, method)
            result, pairs = model.map_clustering(), model.pairwise_marginals()
            expected = float(sum(model.cluster_marginals().values()))
            elapsed = time.perf_counter() - tick
            _validate_pairs(pairs, n)
            labels = partition_labels(result.masks, n)
            key = _key(method, temperature)
            assignments[key] = labels
            methods[key] = {
                "kind": "restricted_hierarchy", "method": method, "temperature": temperature,
                "n_clusters": len(result.masks), "expected_clusters": expected,
                "log_partition_restricted": float(model.log_partition),
                "map_log_energy": float(result.log_energy),
                "map_model_probability_restricted": float(np.exp(min(0., result.log_probability))),
                "pairwise_entropy_nats": pairwise_entropy(pairs), "seconds": elapsed,
                **external_metrics(labels, pairs, truth),
            }
            if key == reference_key:
                reference_pairs = pairs.copy()
    assert reference_pairs is not None
    for method in ("kmeans", "ward", "average"):
        tick = time.perf_counter()
        labels, silhouette, candidates = select_baseline(x, distances, method,
            k_min=settings["k_min"], k_max=settings["k_max"], n_init=settings["n_init"], seed=seed)
        elapsed = time.perf_counter() - tick
        pairs = (labels[:, None] == labels[None, :]).astype(float)
        key = f"baseline_{method}"
        assignments[key] = labels
        methods[key] = {"kind": "hard_baseline", "method": method,
            "n_clusters": len(np.unique(labels)), "expected_clusters": None,
            "log_partition_restricted": None, "map_model_probability_restricted": None,
            "pairwise_entropy_nats": 0., "silhouette": silhouette,
            "silhouette_candidates": candidates, "seconds": elapsed,
            **external_metrics(labels, pairs, truth)}

    stability, exact_rows = [], []
    # Separate RNG streams keep draws unchanged when another repeat count changes.
    stability_rng, exact_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    subset_size = min(n - 1, max(2, int(np.floor(settings["stability_fraction"] * n)))) if n > 2 else 2
    for repeat in range(settings["stability_repeats"]):
        tick = time.perf_counter()
        rows = np.sort(stability_rng.choice(n, subset_size, replace=False))
        _, sub_scores, _, chosen, _, sub_diagnostics = preprocess(raw[rows], settings["top_features"])
        model = _fit(sub_scores, settings["reference_temperature"], settings["reference_method"])
        result, pairs = model.map_clustering(), model.pairwise_marginals()
        _validate_pairs(pairs, len(rows))
        labels = partition_labels(result.masks, len(rows))
        upper = np.triu_indices(len(rows), 1)
        stability.append({"repeat": repeat, "method": settings["reference_method"],
            "temperature": settings["reference_temperature"], "n_rows": len(rows),
            "actual_fraction": len(rows) / n, "n_clusters": len(result.masks),
            "ari_full_map_vs_refit": float(adjusted_rand_score(assignments[reference_key][rows], labels)),
            "pairwise_rmse_full_vs_refit": float(np.sqrt(np.mean((reference_pairs[np.ix_(rows, rows)][upper] - pairs[upper]) ** 2))),
            "row_indices": rows.tolist(), "selected_feature_indices": chosen.tolist(),
            "median_offdiagonal_distance": sub_diagnostics["median_offdiagonal_distance"],
            "seconds": time.perf_counter() - tick})

    exact_size = min(n, settings["exact_subset_size"])
    for repeat in range(settings["exact_subset_repeats"]):
        tick = time.perf_counter()
        rows = np.sort(exact_rng.choice(n, exact_size, replace=False))
        _, sub_scores, _, chosen, _, sub_diagnostics = preprocess(raw[rows], settings["top_features"])
        sub_preprocessing_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        exact = ClusterTrellis.from_pairwise(sub_scores, temperature=settings["reference_temperature"], max_items=10).fit()
        exact_map, exact_pairs = exact.map_clustering(), exact.pairwise_marginals()
        exact_seconds = time.perf_counter() - tick
        _validate_pairs(exact_pairs, exact_size)
        upper = np.triu_indices(exact_size, 1)
        for method in ("average", "complete"):
            tick = time.perf_counter()
            model = _fit(sub_scores, settings["reference_temperature"], method)
            result, pairs = model.map_clustering(), model.pairwise_marginals()
            tree_seconds = time.perf_counter() - tick
            _validate_pairs(pairs, exact_size)
            log_mass = float(model.log_partition - exact.log_partition)
            regret = float(exact_map.log_energy - result.log_energy)
            if log_mass > 1e-7 or regret < -1e-7:
                raise AssertionError("restricted tree violates exact subset mass/MAP bounds")
            labels = partition_labels(result.masks, exact_size)
            exact_rows.append({"repeat": repeat, "method": method,
                "temperature": settings["reference_temperature"], "n_rows": exact_size,
                "log_partition_full_exact_subset": float(exact.log_partition),
                "log_partition_restricted": float(model.log_partition),
                "log_retained_mass": min(0., log_mass),
                "retained_mass": float(np.exp(min(0., log_mass))),
                "map_energy_regret": max(0., regret),
                "pairwise_rmse_vs_exact": float(np.sqrt(np.mean((pairs[upper] - exact_pairs[upper]) ** 2))),
                "ari_map_vs_exact": float(adjusted_rand_score(partition_labels(exact_map.masks, exact_size), labels)),
                "ari_vs_labels": external_metrics(labels, pairs, truth[rows])["ari"],
                "row_indices": rows.tolist(), "selected_feature_indices": chosen.tolist(),
                "median_offdiagonal_distance": sub_diagnostics["median_offdiagonal_distance"],
                "subset_preprocessing_seconds": sub_preprocessing_seconds,
                "exact_seconds": exact_seconds, "tree_seconds": tree_seconds})

    known = truth[np.char.strip(truth) != ""]
    row_counts = [n] + [r["n_rows"] for r in stability] + [r["n_rows"] for r in exact_rows]
    report = {
        "dataset": dataset, "prepared": str(Path(prepared).resolve()), "n_items": n,
        "n_features_available": raw.shape[1], "n_features_selected": len(selected),
        "settings": settings, "reference": reference_key, "preprocessing": diagnostics,
        "selected_feature_indices": selected.tolist(), "selected_feature_ids": data["feature_ids"][selected].tolist(),
        "min_fit_rows": min(row_counts), "max_fit_rows": max(row_counts),
        "n_labeled_rows": len(known), "n_supplied_label_classes": len(np.unique(known)),
        "external_metrics_available": len(np.unique(known)) >= 2,
        "interpretation": "Exploratory labelled extensions, not an original-data reproduction or clinical validation. Supplied nonempty labels are evaluation/display only; no label-driven tuning or row ordering in inference.",
        "probability_scope": "Normalized over stop-or-split cuts of each fitted hierarchy ONLY. Full-cohort full exact logZ and retained mass are unavailable and not estimated.",
        "objective": "within; sum of unordered within-cluster pair scores / temperature",
        "stability_interpretation": "Patient resampling stability, not independent generalization and not exact error. Independently refit feature selection/kernel and reference hierarchy on each draw; n=2 uses both rows.",
        "exact_subsets_interpretation": "True retained mass and approximation error only for these freshly preprocessed small subsets; not a bound on full-cohort error.",
        "baseline_selection": "Maximum Euclidean silhouette on selected already-log features, K ascending with smaller-K ties; sample_size=min(n,500), fixed seed; KMeans n_init from settings; no truth.",
        "pairwise_metric_domain": "unique offdiagonal pairs i<j; entropy in nats; external metrics use only supplied nonempty labels and require >=2 classes",
        "timing_convention": "perf_counter wall seconds. Full preprocessing shared and separately timed; tree seconds include hierarchy/energies/DP/MAP/marginals, exclude metrics. Baseline seconds include K search/silhouette. Stability seconds include draw/preprocessing/inference/metrics. Exact preprocessing/full inference shared per repeat and repeated in each method row: do not sum them twice. Analysis seconds include loading and metrics, exclude output/plotting/validation; no cached-inference speed claims.",
        "preprocessing_seconds": preprocessing_seconds,
        "analysis_seconds": time.perf_counter() - started,
        "methods": methods, "stability": stability, "exact_subsets": exact_rows,
    }
    # allow_nan=False is a hard gate before creating any misleading result JSON.
    serialized = json.dumps(report, indent=2, allow_nan=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(serialized + "\n")
    pd.DataFrame([{"method_id": key, **{k: v for k, v in row.items() if not isinstance(v, (list, dict))}}
                  for key, row in methods.items()]).to_csv(output_dir / "method_metrics.csv", index=False)
    pd.DataFrame({"sample_id": data["sample_ids"], "patient_id": data["patient_ids"],
                  "external_label": truth, **assignments}).to_csv(output_dir / "assignments.csv", index=False)
    _save_rows(output_dir / "stability.csv", stability,
               ["repeat", "method", "temperature", "n_rows", "ari_full_map_vs_refit", "n_clusters", "pairwise_rmse_full_vs_refit"])
    _save_rows(output_dir / "exact_subsets.csv", exact_rows,
               ["repeat", "method", "temperature", "n_rows", "retained_mass", "map_energy_regret", "pairwise_rmse_vs_exact"])
    pd.DataFrame({"rank": np.arange(1, len(selected) + 1), "feature_index": selected,
                  "feature_id": data["feature_ids"][selected], "variance": variances[selected]}).to_csv(output_dir / "selected_features.csv", index=False)
    np.save(output_dir / "reference_pairs.npy", reference_pairs, allow_pickle=False)
    validate_artifacts(output_dir, n)
    return report


def _save_rows(path, rows, empty_columns):
    # JSON lists in CSV keep subset identities/features auditable and reversible.
    serializable = [{key: json.dumps(value) if isinstance(value, list) else value
                     for key, value in row.items()} for row in rows]
    pd.DataFrame(serializable, columns=None if rows else empty_columns).to_csv(path, index=False)




def validate_artifacts(output_dir: Path, n_items: int):
    """Read back required outputs, counts, finite numerics, exact-subset bounds."""
    output_dir = Path(output_dir)
    def reject_constant(value):
        raise ValueError(f"nonfinite JSON constant {value}")
    report = json.loads((output_dir / "metrics.json").read_text(), parse_constant=reject_constant)
    if report["n_items"] != n_items:
        raise AssertionError("metrics row count mismatch")
    methods = pd.read_csv(output_dir / "method_metrics.csv")
    assignments = pd.read_csv(output_dir / "assignments.csv")
    features = pd.read_csv(output_dir / "selected_features.csv")
    stability = pd.read_csv(output_dir / "stability.csv")
    exact = pd.read_csv(output_dir / "exact_subsets.csv")
    settings = report["settings"]
    if len(methods) != len(report["methods"]) or set(methods.method_id) != set(report["methods"]):
        raise AssertionError("method metrics mismatch")
    if len(assignments) != n_items or assignments.patient_id.nunique() != n_items:
        raise AssertionError("assignment row/patient count mismatch")
    if len(features) != report["n_features_selected"] or features.feature_index.tolist() != report["selected_feature_indices"]:
        raise AssertionError("selected feature artifact mismatch")
    if len(stability) != settings["stability_repeats"] or len(exact) != 2 * settings["exact_subset_repeats"]:
        raise AssertionError("resampling/exact subset count mismatch")
    for frame in (methods, assignments, features, stability, exact):
        numeric = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if np.isinf(numeric).any():
            raise AssertionError("infinite CSV value")
    for key in report["methods"]:
        if key not in assignments or assignments[key].isna().any():
            raise AssertionError("missing method assignments")
        if assignments[key].nunique() != report["methods"][key]["n_clusters"]:
            raise AssertionError("assignment cluster count mismatch")
    if len(exact):
        for _, group in exact.groupby("repeat"):
            if set(group.method) != {"average", "complete"} or len(group) != 2:
                raise AssertionError("missing exact subset method")
        required = exact[["retained_mass", "map_energy_regret", "pairwise_rmse_vs_exact"]].to_numpy()
        if not np.isfinite(required).all() or np.any(required < 0) or np.any(exact.retained_mass > 1) or np.any(exact.pairwise_rmse_vs_exact > 1):
            raise AssertionError("invalid exact subset comparison")
        reconstructed = np.exp(exact.log_partition_restricted - exact.log_partition_full_exact_subset)
        if not np.allclose(exact.retained_mass, reconstructed, atol=1e-9, rtol=1e-7):
            raise AssertionError("exact subset retained mass disagrees with logZ")
    pairs = np.load(output_dir / "reference_pairs.npy", allow_pickle=False)
    _validate_pairs(pairs, n_items)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = evaluate_large(args.prepared, yaml.safe_load(args.config.read_text()), args.dataset, args.output_dir)
    print(json.dumps({"dataset": args.dataset, "n_items": report["n_items"],
                      "output_dir": str(args.output_dir.resolve()), "artifacts_validated": True}, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
