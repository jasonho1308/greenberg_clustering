"""Evaluate prepared TCGA arrays; no downloading or label-driven tuning.

Exact/support probabilities describe the specified clustering model, not clinical
risk or biologically calibrated probabilities. Perturb-and-MAP is NOT an exact
posterior sampler: independently perturb each upper-triangle entry of scores/T
by Gumbel(location=0, scale=1) - Euler's gamma, reflect symmetrically, then solve
the original within-minus-across objective at temperature 1. Diagonals stay zero.
The full D-dependent energy constants are retained, including under perturbation.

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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
import yaml

from .core import ClusterTrellis, correlation_log_energies, indices
from .supports import hierarchical_tree, paired_atom_sparse


class BatchedSubsetMAP:
    """Cardinality-batched anchored MAP DP, O(3**n) time AND transition memory.

    All candidates in each row contain the state's least-significant item.
    Candidates ascend numerically, matching the core's smallest-mask tie rule.
    Working values are O(2**n), apart from the precomputed transition matrices
    and one cardinality's candidate value array. Never use for n>12.
    """
    def __init__(self, n_items: int):
        if isinstance(n_items, bool) or not isinstance(n_items, (int, np.integer)) or not 0 <= n_items <= 12:
            raise ValueError("accelerator requires integer n_items in [0,12]")
        self.n_items = int(n_items)
        self.full_mask = (1 << self.n_items) - 1
        self.batches = []
        for k in range(1, self.n_items + 1):
            states = np.array([s for s in range(1, self.full_mask + 1) if s.bit_count() == k], dtype=np.int32)
            candidates = np.empty((len(states), 1 << (k - 1)), dtype=np.int32)
            for row, state in enumerate(states):
                state = int(state)
                anchor, tail = state & -state, state ^ (state & -state)
                sub, descending = tail, []
                while True:
                    descending.append(sub | anchor)
                    if sub == 0:
                        break
                    sub = (sub - 1) & tail
                candidates[row] = descending[::-1]
            self.batches.append((states, candidates, states[:, None] ^ candidates))
        self.transition_count = sum(c.size for _, c, _ in self.batches)
        masks = np.arange(self.full_mask + 1, dtype=np.int32)
        self.membership = ((masks[:, None] >> np.arange(self.n_items)) & 1).astype(float)
        self.upper = np.triu_indices(self.n_items, 1)
        self.pair_membership = self.membership[:, self.upper[0]] * self.membership[:, self.upper[1]]

    def energies_from_scores(self, scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """All block E_D(C)=[2 internal(C)-incident_D(C)/2]/T.

        D is the full matrix, NOT each candidate subset. Constants must not be
        dropped: they affect log Z even when the MAP partition is unchanged.
        """
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (self.n_items, self.n_items) or not np.isfinite(scores).all():
            raise ValueError("scores have wrong shape or nonfinite entries")
        if not np.allclose(scores, scores.T, rtol=1e-12, atol=1e-12) or not np.allclose(np.diag(scores), 0, atol=1e-12):
            raise ValueError("scores must be symmetric with zero diagonal")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        scores = (scores + scores.T) / 2
        values = (2 * (self.pair_membership @ scores[self.upper]) - 0.5 * (self.membership @ scores.sum(axis=1))) / temperature
        values[0] = -np.inf
        if not np.isfinite(values[1:]).all():
            raise ValueError("score/temperature overflow")
        return values

    def solve(self, log_energies: np.ndarray) -> tuple[tuple[int, ...], float]:
        energies = np.asarray(log_energies, dtype=float)
        if energies.shape != (self.full_mask + 1,) or np.isnan(energies).any() or np.isposinf(energies).any():
            raise ValueError("energies must have length 2**n and be finite or -inf")
        best = np.full(self.full_mask + 1, -np.inf)
        choice = np.zeros(self.full_mask + 1, dtype=np.int32)
        best[0] = 0
        for states, candidates, remainders in self.batches:
            values = energies[candidates] + best[remainders]
            arg = values.argmax(axis=1)
            best[states] = values[np.arange(len(states)), arg]
            choice[states] = candidates[np.arange(len(states)), arg]
        if not np.isfinite(best[self.full_mask]):
            raise ValueError("no finite valid partition or floating-point overflow")
        state, partition = self.full_mask, []
        while state:
            cluster = int(choice[state])
            partition.append(cluster)
            state ^= cluster
        return tuple(partition), float(best[self.full_mask])


def partition_labels(partition, n: int) -> np.ndarray:
    labels = np.full(n, -1, dtype=int)
    seen = 0
    for k, mask in enumerate(partition):
        mask = int(mask)
        if mask <= 0 or mask >= (1 << n) or seen & mask:
            raise ValueError("invalid/overlapping cluster masks")
        seen |= mask
        labels[list(indices(mask))] = k
    if seen != (1 << n) - 1:
        raise ValueError("partition must cover all observations")
    return labels


def labels_partition(labels: np.ndarray) -> tuple[int, ...]:
    return tuple(sum(1 << int(i) for i in np.flatnonzero(labels == label)) for label in np.unique(labels))


def empirical_pairs(partitions, n: int) -> np.ndarray:
    if not partitions:
        raise ValueError("at least one sample required")
    result = np.zeros((n, n), dtype=float)
    for partition in partitions:
        labels = partition_labels(partition, n)
        result += labels[:, None] == labels[None, :]
    return result / len(partitions)


def perturb_map_samples(scores, temperature: float, n_samples: int, seed: int, accelerator=None):
    """Mean-centered pairwise Gumbel heuristic, not exact posterior sampling."""
    if not isinstance(n_samples, (int, np.integer)) or n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    scores = np.asarray(scores, dtype=float)
    accelerator = accelerator or BatchedSubsetMAP(len(scores))
    # Validate the unperturbed input before normalization (including T).
    accelerator.energies_from_scores(scores, temperature)
    normalized = scores / temperature
    rng, samples = np.random.default_rng(seed), []
    upper = accelerator.upper
    for _ in range(n_samples):
        perturbed = normalized.copy()
        perturbed[upper] += rng.gumbel(0.0, 1.0, len(upper[0])) - np.euler_gamma
        perturbed[(upper[1], upper[0])] = perturbed[upper]
        partition, _ = accelerator.solve(accelerator.energies_from_scores(perturbed))
        samples.append(partition)
    return samples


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
            methods[name]["sampling_convention"] = "Independent upper-triangle Gumbel(0,scale=1)-EulerGamma added to scores/T; mirrored; within-minus-across MAP at T=1. NOT exact posterior sampling."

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
              "objective": "within-minus-across; block energy=(2*internal-incident_D/2)/T; constants retained",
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
    _plot_results(output_dir, dataset, setting, matrices, data["sample_ids"], truth)
    validate_artifacts(output_dir, n)
    return report


def _plot_results(output_dir, dataset, setting, matrices, sample_ids, truth):
    tick_labels = [f"{s} [{label}]" if label else str(s) for s, label in zip(sample_ids, truth)]
    fig, axes = plt.subplots(2, 4, figsize=(24, 12), constrained_layout=True)
    for ax, (name, pairs) in zip(axes.flat, matrices.items()):
        image = ax.imshow(pairs, vmin=0, vmax=1, cmap="viridis")
        ax.set_title(f"{name}: P(same cluster)" if name not in {"kmeans", "ward", "average"} else f"{name}: hard co-clustering")
        ax.set_xticks(range(len(tick_labels)), tick_labels, rotation=90, fontsize=5)
        ax.set_yticks(range(len(tick_labels)), tick_labels, fontsize=5)
        fig.colorbar(image, ax=ax, shrink=0.7)
    fig.suptitle(f"{dataset} / {setting}: model uncertainty, not clinical probabilities")
    fig.savefig(output_dir / "uncertainty.png", dpi=130)
    plt.close(fig)
    approximate = [(name, pairs) for name, pairs in matrices.items() if name != "exact"]
    fig, axes = plt.subplots(2, 4, figsize=(15, 8), constrained_layout=True)
    upper = np.triu_indices(len(sample_ids), 1)
    for ax, (name, pairs) in zip(axes.flat, approximate):
        ax.scatter(matrices["exact"][upper], pairs[upper], alpha=0.65, s=15)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="Exact pair marginal", ylabel="Comparison pair marginal", title=name)
    for ax in list(axes.flat)[len(approximate):]:
        ax.set_visible(False)
    fig.suptitle(f"{dataset} / {setting}: unique off-diagonal pairs")
    fig.savefig(output_dir / "approximation_scatter.png", dpi=150)
    plt.close(fig)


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
    for filename in ("uncertainty.png", "approximation_scatter.png"):
        image = plt.imread(output_dir / filename)
        if image.ndim != 3 or min(image.shape[:2]) < 100 or not np.isfinite(image).all():
            raise AssertionError(f"invalid image {filename}")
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
