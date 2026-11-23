"""Evaluate prepared TCGA arrays; no downloading or label-driven tuning.

Exact/support probabilities describe the specified clustering model, not clinical
risk or biologically calibrated probabilities. Perturb-and-MAP is NOT an exact
posterior sampler: independently perturb each upper-triangle entry of scores/T
by Gumbel(location=0, scale=1) - Euler's gamma, reflect symmetrically, then solve
the paper's within-only objective at temperature 1. Diagonals stay zero.

The evaluation-only NumPy MAP accelerator deliberately materializes O(3**n)
anchored candidate/remainder transitions (unlike the storage-efficient core).
Its use is guarded at n<=12. Real inputs must be prepared separately.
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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
import yaml

from greenberg_clustering.core import ClusterTrellis, correlation_log_energies, indices
from greenberg_clustering.supports import hierarchical_tree, paired_atom_sparse
from greenberg_clustering.partition_utils import (BatchedSubsetMAP, partition_labels, labels_partition, empirical_pairs, perturb_map_samples)












def select_baseline(expression, method: str, k_min=2, k_max=6, n_init=20, seed=3353):
    """Max silhouette on the SAME log-expression features; ties use smaller K.

    No external labels are accepted by this function. Degenerate candidate
    clusterings are excluded; if all are invalid, return one cluster and null
    silhouette rather than use truth or pretend that model selection succeeded.
    """
    expression = np.asarray(expression, dtype=float)
    if method not in {"kmeans", "ward", "average"}:
        raise ValueError("unknown baseline")
    if k_min < 2 or k_max < k_min or n_init < 1:
        raise ValueError("invalid baseline search configuration")
    n, candidates = len(expression), []
    hierarchy = linkage(expression, method=method, metric="euclidean") if method != "kmeans" else None
    for k in range(k_min, min(k_max, n - 1) + 1):
        if method == "kmeans":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(expression)
        else:
            labels = cut_tree(hierarchy, n_clusters=[k]).ravel()
        unique = len(np.unique(labels))
        if unique != k or unique < 2 or unique >= n:
            continue
        silhouette = float(silhouette_score(expression, labels, metric="euclidean"))
        if np.isfinite(silhouette):
            candidates.append((k, silhouette, labels))
    if not candidates:
        return np.zeros(n, dtype=int), None, []
    winner = max(candidates, key=lambda item: (item[1], -item[0]))
    return winner[2], winner[1], [{"k": k, "silhouette": s} for k, s, _ in candidates]


def pair_errors(pairs, reference):
    errors = (pairs - reference)[np.triu_indices(len(reference), 1)]
    return {"pairwise_rmse_vs_exact": float(np.sqrt(np.mean(errors ** 2))),
            "pairwise_mae_vs_exact": float(np.mean(np.abs(errors))),
            "pairwise_max_error_vs_exact": float(np.max(np.abs(errors)))}


def external_metrics(labels, pairs, truth):
    if not np.any(truth != ""):
        return {"ari": None, "nmi": None, "brier": None}
    if np.any(truth == ""):
        raise ValueError("external labels must be complete or all empty")
    upper = np.triu_indices(len(truth), 1)
    target = (truth[:, None] == truth[None, :])[upper]
    return {"ari": float(adjusted_rand_score(truth, labels)),
            "nmi": float(normalized_mutual_info_score(truth, labels)),
            "brier": float(np.mean((pairs[upper] - target) ** 2))}


def load_prepared(path: Path, max_items=12):
    required = {"scores", "log_expression", "distances", "sample_ids", "case_ids", "labels", "feature_ids", "gene_symbols"}
    with np.load(path, allow_pickle=False) as archive:
        if not required <= set(archive.files):
            raise ValueError(f"missing prepared arrays: {sorted(required - set(archive.files))}")
        data = {key: archive[key] for key in required}
    scores = np.asarray(data["scores"], dtype=float)
    n = len(scores)
    if not 2 <= n <= min(int(max_items), 12):
        raise ValueError("prepared n_items must lie in [2,min(max_exact_items,12)]")
    # Core validates finite, symmetric, zero diagonal score convention.
    correlation_log_energies(scores, max_items=12)
    upper = np.triu_indices(n, 1)
    if abs(float(scores[upper].mean())) > 1e-10 * max(1.0, float(np.max(np.abs(scores)))):
        raise ValueError("prepared scores must be off-diagonal centered")
    x = np.asarray(data["log_expression"], dtype=float)
    if x.ndim != 2 or x.shape[0] != n or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("log_expression must be finite samples x features")
    for key in ("sample_ids", "case_ids", "labels"):
        if data[key].shape != (n,) or data[key].dtype.kind != "U":
            raise ValueError(f"{key} must be a Unicode n-vector")
    for key in ("feature_ids", "gene_symbols"):
        if data[key].shape != (x.shape[1],) or data[key].dtype.kind != "U":
            raise ValueError(f"{key} must be a Unicode feature vector")
    if len(set(data["sample_ids"])) != n or np.any(data["sample_ids"] == ""):
        raise ValueError("sample_ids must be unique and nonempty")
    if np.any(data["labels"] != "") and np.any(data["labels"] == ""):
        raise ValueError("labels must be complete or all empty")
    d = np.asarray(data["distances"], dtype=float)
    if d.shape != (n, n) or not np.isfinite(d).all() or not np.allclose(d, squareform(pdist(x)), rtol=1e-7, atol=1e-9):
        raise ValueError("distances must equal Euclidean log-expression distances")
    return data


def _integer_setting(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def evaluate(prepared: Path, config: dict, setting: str, dataset: str, output_dir: Path):
    prepared, output_dir = Path(prepared), Path(output_dir)
    setting_config = config["settings"][setting]
    temperature = float(setting_config["temperature"])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive and finite")
    if setting_config["kernel"] not in {"literal", "median_sd"}:
        raise ValueError("unknown prepared kernel")
    data = load_prepared(prepared, config.get("max_exact_items", 12))
    adjacent = prepared.with_suffix(".json")
    metadata = json.loads(adjacent.read_text()) if adjacent.exists() else None
    # Support both a direct kernel string and preprocessing metadata nesting.
    observed_kernel = None
    if metadata:
        observed_kernel = metadata.get("kernel")
        if isinstance(observed_kernel, dict):
            observed_kernel = observed_kernel.get("name", observed_kernel.get("kind"))
        if observed_kernel is None and isinstance(metadata.get("preprocessing"), dict):
            observed_kernel = metadata["preprocessing"].get("kernel")
        if observed_kernel is not None and observed_kernel != setting_config["kernel"]:
            raise ValueError("prepared kernel metadata disagrees with selected setting")
    scores, x, truth = data["scores"], data["log_expression"], data["labels"]
    n, evaluation = len(scores), config.get("evaluation", {})
    seed = _integer_setting(config.get("seed", 3353), "seed", 0)
    mc_count = _integer_setting(evaluation.get("posterior_samples", 500), "posterior_samples")
    perturb_count = _integer_setting(evaluation.get("gumbel_samples", 200), "gumbel_samples")
    methods, matrices, assignments = {}, {}, {}
    start = time.perf_counter()
    energies = correlation_log_energies(scores, temperature=temperature, max_items=12)
    exact = ClusterTrellis(energies, max_items=12).fit()
    exact_pairs = exact.pairwise_marginals()
    exact_map = exact.map_clustering()
    exact_seconds = time.perf_counter() - start

    def record(name, partition, pairs, seconds, *, log_partition=None, retained_mass=None, expected_clusters=None, map_log_energy=None, **extra):
        labels = partition_labels(partition, n)
        value = float(sum(energies[s] for s in partition))
        matrices[name], assignments[name] = pairs, labels
        methods[name] = {"n_clusters": len(partition), "expected_clusters": expected_clusters,
                         "seconds": float(seconds), "map_log_energy": map_log_energy,
                         "partition_log_energy": value, "log_partition": log_partition,
                         "retained_mass": retained_mass,
                         "map_energy_regret": max(0.0, float(exact_map.log_energy - value)),
                         "map_energy_gap": max(0.0, float(exact_map.log_energy - value)),
                         **pair_errors(pairs, exact_pairs), **external_metrics(labels, pairs, truth), **extra}

    record("exact", exact_map.masks, exact_pairs, exact_seconds, log_partition=float(exact.log_partition),
           retained_mass=1.0, expected_clusters=float(sum(exact.cluster_marginals().values())),
           map_log_energy=float(exact_map.log_energy), representative="exact MAP")
    atom_order = np.random.default_rng(seed + 2).permutation(n)
    for name, build in (("tree", lambda: hierarchical_tree(scores, energies)),
                        ("paired_atom", lambda: paired_atom_sparse(n, energies, order=atom_order).fit())):
        start = time.perf_counter()
        support = build()
        result, pairs = support.map_clustering(), support.pairwise_marginals()
        expected = float(sum(support.cluster_marginals().values()))
        elapsed = time.perf_counter() - start
        log_mass = float(support.log_partition - exact.log_partition)
        if log_mass > 1e-8:
            raise AssertionError("restricted support has more mass than exact posterior")
        record(name, result.masks, pairs, elapsed, log_partition=float(support.log_partition),
               retained_mass=float(np.exp(min(0.0, log_mass))), log_retained_mass=min(0.0, log_mass),
               expected_clusters=expected, map_log_energy=float(result.log_energy), representative="support MAP")

    for name in ("exact_mc", "perturb_map"):
        start = time.perf_counter()
        if name == "exact_mc":
            samples = exact.sample(mc_count, seed=seed)
            accelerator_metadata = {}
        else:
            accelerator = BatchedSubsetMAP(n)
            samples = perturb_map_samples(scores, temperature, perturb_count, seed + 1, accelerator)
            accelerator_metadata = {"accelerator_transition_count": accelerator.transition_count,
                                    "accelerator_transition_bytes": sum(c.nbytes + r.nbytes for _, c, r in accelerator.batches)}
        pairs = empirical_pairs(samples, n)
        best_sample = max(samples, key=lambda partition: sum(energies[s] for s in partition))
        elapsed = time.perf_counter() - start
        record(name, best_sample, pairs, elapsed, expected_clusters=float(np.mean([len(p) for p in samples])),
               sample_count=len(samples), representative="best original-model energy among sampled partitions; NOT certified MAP",
               best_observed_log_energy=float(sum(energies[s] for s in best_sample)), **accelerator_metadata)
        if name == "exact_mc":
            p = exact_pairs[np.triu_indices(n, 1)]
            methods[name]["expected_pairwise_mse_under_iid_exact_sampling"] = float(np.mean(p * (1 - p)) / mc_count)
            methods[name]["max_pairwise_mc_standard_error"] = float(np.sqrt(np.max(p * (1 - p)) / mc_count))
        else:
            methods[name]["sampling_convention"] = "Independent upper-triangle Gumbel(0,scale=1)-EulerGamma added to scores/T; mirrored; within-only MAP at T=1. NOT exact posterior sampling."

    for name in ("kmeans", "ward", "average"):
        start = time.perf_counter()
        labels, silhouette, candidates = select_baseline(x, name,
            _integer_setting(evaluation.get("baseline_k_min", 2), "baseline_k_min", 2),
            _integer_setting(evaluation.get("baseline_k_max", 6), "baseline_k_max", 2),
            _integer_setting(evaluation.get("baseline_n_init", 20), "baseline_n_init"), seed)
        partition = labels_partition(labels)
        pairs = (labels[:, None] == labels[None, :]).astype(float)
        record(name, partition, pairs, time.perf_counter() - start, silhouette=silhouette,
               k_chosen=len(partition), silhouette_candidates=candidates,
               representative="maximum-silhouette hard clustering; not original-model MAP")

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {"dataset": dataset, "setting": setting, "n_items": n, "n_features": x.shape[1],
              "temperature": temperature, "kernel": setting_config["kernel"], "seed": seed,
              "prepared": str(prepared.resolve()), "prepared_metadata": metadata,
              "kernel_metadata_verified": observed_kernel is not None,
              "objective": "within; block log energy=sum of unordered internal pair scores/T",
              "external_labels_available": bool(np.any(truth != "")),
              "pairwise_error_domain": "unique off-diagonal pairs i<j; no clipping or epsilon replacement",
              "external_metrics_interpretation": "Descriptive label agreement only, not biological probability calibration or clinical validation. ARI/NMI use representative partitions; Brier uses pairwise matrices. Labels never select K or settings.",
              "baseline_selection": "max silhouette, Euclidean selected log-expression; ascending K breaks ties; fixed settings untuned",
              "paired_atom_support": "seeded random row permutation (seed+2), independent of labels, paired into indivisible atoms; illustrative order-dependent support",
              "paired_atom_order": atom_order.tolist(),
              "tree_support": "average linkage on max(scores)-scores; stop-or-split tree cuts",
              "timing_convention": "exact includes energy construction/inference/marginals; restricted supports share original energies; exact_mc shares fitted exact DP; perturb_map includes accelerator construction; baselines include K search; metrics/plot I/O excluded",
              "methods": methods}
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    pd.DataFrame([{"method": name, **{k: v for k, v in row.items() if not isinstance(v, (list, dict))}} for name, row in methods.items()]).to_csv(output_dir / "method_metrics.csv", index=False)
    upper = np.triu_indices(n, 1)
    pair_table = {"sample_i": data["sample_ids"][upper[0]], "sample_j": data["sample_ids"][upper[1]]}
    for name, matrix in matrices.items():
        np.savetxt(output_dir / f"pairwise_{name}.csv", matrix, delimiter=",", fmt="%.17g")
        pair_table[name] = matrix[upper]
    pd.DataFrame(pair_table).to_csv(output_dir / "pairwise_comparison.csv", index=False)
    pd.DataFrame({"sample_id": data["sample_ids"], "case_id": data["case_ids"], "external_label": truth, **assignments}).to_csv(output_dir / "assignments.csv", index=False)
    validate_artifacts(output_dir, n)
    return report




def validate_artifacts(output_dir: Path, n_items: int):
    """Read back every required output, rejecting malformed/nonfinite artifacts."""
    output_dir = Path(output_dir)
    report = json.loads((output_dir / "metrics.json").read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    names = {"exact", "tree", "paired_atom", "perturb_map", "exact_mc", "kmeans", "ward", "average"}
    if set(report["methods"]) != names or report["n_items"] != n_items:
        raise AssertionError("metrics methods/count mismatch")
    table = pd.read_csv(output_dir / "method_metrics.csv")
    if len(table) != len(names) or set(table["method"]) != names:
        raise AssertionError("method CSV mismatch")
    for name in names:
        pairs = np.loadtxt(output_dir / f"pairwise_{name}.csv", delimiter=",")
        if pairs.shape != (n_items, n_items) or not np.isfinite(pairs).all() or np.any((pairs < 0) | (pairs > 1)):
            raise AssertionError(f"invalid pairwise artifact {name}")
        if not np.allclose(pairs, pairs.T) or not np.allclose(np.diag(pairs), 1):
            raise AssertionError(f"invalid pairwise symmetry/diagonal {name}")
    assignments = pd.read_csv(output_dir / "assignments.csv")
    comparison = pd.read_csv(output_dir / "pairwise_comparison.csv")
    if len(assignments) != n_items or len(comparison) != n_items * (n_items - 1) // 2:
        raise AssertionError("assignment or pair comparison count mismatch")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--setting", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text())
    report = evaluate(args.prepared, config, args.setting, args.dataset, args.output_dir)
    print(json.dumps({"dataset": report["dataset"], "setting": report["setting"], "n_items": report["n_items"], "output_dir": str(args.output_dir.resolve()), "artifacts_validated": True}, allow_nan=False))
    return report


if __name__ == "__main__":
    main()
