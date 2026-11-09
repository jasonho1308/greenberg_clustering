"""Independent small-instance checks; fixtures are SYNTHETIC, not TCGA data."""
import itertools
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform
from scipy.special import logsumexp
import yaml

from greenberg_clustering import ClusterTrellis, correlation_log_energies
from greenberg_clustering.supports import hierarchical_tree, paired_atom_sparse
from greenberg_clustering.evaluation import (BatchedSubsetMAP, empirical_pairs, evaluate,
                             external_metrics, load_prepared, pair_errors,
                             partition_labels, perturb_map_samples,
                             select_baseline, validate_artifacts)


def enumerate_partitions(n):
    # Restricted-growth recursion, independent of the anchored subset DP.
    if n == 0:
        return [()]
    result = []
    def visit(item, blocks):
        if item == n:
            result.append(tuple(blocks))
            return
        for j in range(len(blocks)):
            updated = list(blocks)
            updated[j] |= 1 << item
            visit(item + 1, updated)
        visit(item + 1, blocks + [1 << item])
    visit(0, [])
    return result


@pytest.mark.parametrize("n", range(7))
def test_accelerator_vs_core_and_independent_enumerator(n):
    rng = np.random.default_rng(400 + n)
    accelerator = BatchedSubsetMAP(n)
    assert accelerator.transition_count == (3 ** n - 1) // 2
    for repeat in range(3):
        energies = rng.normal(size=1 << n)
        energies[0] = -np.inf
        partition, best = accelerator.solve(energies)
        core = ClusterTrellis(energies)
        expected = core.map_clustering()
        assert partition == expected.masks
        assert best == pytest.approx(expected.log_energy)
        partitions = enumerate_partitions(n)
        values = np.array([sum(energies[s] for s in p) for p in partitions])
        assert best == pytest.approx(values.max())
        assert core.log_partition == pytest.approx(logsumexp(values))
        pairs = np.zeros((n, n))
        expected_k = 0.0
        for p, weight in zip(partitions, np.exp(values - logsumexp(values))):
            labels = partition_labels(p, n)
            pairs += weight * (labels[:, None] == labels[None, :])
            expected_k += weight * len(p)
        assert np.allclose(core.pairwise_marginals(), pairs)
        assert sum(core.cluster_marginals().values()) == pytest.approx(expected_k)


@pytest.mark.parametrize("n", [1, 2, 5, 8, 12])
def test_full_score_energies_keep_D_constants_and_temperature(n):
    rng = np.random.default_rng(22 + n)
    scores = rng.normal(size=(n, n))
    scores = (scores + scores.T) / 2
    np.fill_diagonal(scores, 0)
    accelerator = BatchedSubsetMAP(n)
    for temperature in (0.5, 1.0, 2.0):
        energies = accelerator.energies_from_scores(scores, temperature)
        expected = correlation_log_energies(scores, temperature=temperature)
        assert np.allclose(energies, expected, atol=1e-12)
        # Independently evaluate an arbitrary whole partition's within-across.
        labels = np.arange(n) % 3
        partition = tuple(sum(1 << int(i) for i in np.flatnonzero(labels == k)) for k in np.unique(labels))
        score = sum(scores[i, j] * (1 if labels[i] == labels[j] else -1)
                    for i in range(n) for j in range(i + 1, n)) / temperature
        assert sum(energies[s] for s in partition) == pytest.approx(score, abs=1e-11)
    if n <= 8:
        result, value = accelerator.solve(expected)
        core = ClusterTrellis(expected).map_clustering()
        assert result == core.masks
        assert value == pytest.approx(core.log_energy)


def test_accelerator_ties_forbidden_and_guard():
    accelerator = BatchedSubsetMAP(5)
    energies = np.zeros(32)
    energies[0] = -np.inf
    assert accelerator.solve(energies)[0] == ClusterTrellis(energies).map_clustering().masks
    energies[:] = -np.inf
    for i in range(5):
        energies[1 << i] = 0
    assert accelerator.solve(energies)[0] == (1, 2, 4, 8, 16)
    energies[1] = -np.inf
    with pytest.raises(ValueError):
        accelerator.solve(energies)
    with pytest.raises(ValueError):
        BatchedSubsetMAP(13)
    with pytest.raises(ValueError):
        BatchedSubsetMAP(True)


def test_perturbation_is_exact_documented_pairwise_convention_not_gibbs():
    n, temperature, count, seed = 4, 0.5, 12, 123
    scores = np.array([[0, 1, -2, 0.3], [1, 0, 0.2, -0.8], [-2, 0.2, 0, 0.5], [0.3, -0.8, 0.5, 0]])
    actual = perturb_map_samples(scores, temperature, count, seed)
    rng, upper, expected = np.random.default_rng(seed), np.triu_indices(n, 1), []
    for _ in range(count):
        perturbed = scores / temperature
        perturbed[upper] += rng.gumbel(0, 1, len(upper[0])) - np.euler_gamma
        perturbed[(upper[1], upper[0])] = perturbed[upper]
        expected.append(ClusterTrellis.from_pairwise(perturbed).map_clustering().masks)
    assert actual == expected
    assert perturb_map_samples(scores, temperature, count, seed) == actual
    with pytest.raises(ValueError):
        perturb_map_samples(scores, 0, count, seed)


def test_exact_mc_uniform_sanity_and_preserve_true_zero():
    # Bell(3)=5; precisely two partitions place any specified pair together.
    energies = np.zeros(8)
    energies[0] = -np.inf
    exact = ClusterTrellis(energies)
    assert exact.log_partition == pytest.approx(np.log(5))
    pairs = exact.pairwise_marginals()
    assert pairs[0, 1] == pytest.approx(2 / 5)
    samples = exact.sample(4000, seed=3353)
    assert np.max(np.abs(empirical_pairs(samples, 3) - pairs)) < 0.035
    never_together = empirical_pairs([(1, 2, 4)] * 3, 3)
    assert never_together[0, 1] == 0.0
    assert pair_errors(never_together, pairs)["pairwise_rmse_vs_exact"] == pytest.approx(0.4)


def test_sparse_support_mass_and_regret_against_partition_enumeration():
    scores = np.array([[0, 0.8, -0.2, -0.6], [0.8, 0, -0.4, -0.2], [-0.2, -0.4, 0, 0.6], [-0.6, -0.2, 0.6, 0]])
    energies = correlation_log_energies(scores)
    exact = ClusterTrellis(energies)
    partitions = enumerate_partitions(4)
    for support in (hierarchical_tree(scores, energies), paired_atom_sparse(4, energies)):
        if isinstance(support, ClusterTrellis):
            allowed = {s for s in range(1, 16) if np.isfinite(support.log_energy(s))}
        else:
            allowed = set(support.energies)
        # For a binary hierarchy, every disjoint covering collection of nodes is a cut.
        valid = [p for p in partitions if set(p) <= allowed]
        weights = np.array([sum(energies[s] for s in p) for p in valid])
        assert support.log_partition == pytest.approx(logsumexp(weights))
        mass = np.exp(support.log_partition - exact.log_partition)
        assert 0 < mass <= 1 + 1e-12
        assert support.map_clustering().log_energy <= exact.map_clustering().log_energy + 1e-12
        pairs = np.zeros((4, 4))
        for p, prob in zip(valid, np.exp(weights - logsumexp(weights))):
            labels = partition_labels(p, 4)
            pairs += prob * (labels[:, None] == labels[None, :])
        assert np.allclose(pairs, support.pairwise_marginals())


@pytest.mark.parametrize("method", ["kmeans", "ward", "average"])
def test_baselines_silhouette_only_and_degenerate(method):
    x = np.array([[0, 0], [0.1, 0], [-0.1, 0], [10, 0], [10.1, 0], [9.9, 0]])
    labels, silhouette, candidates = select_baseline(x, method, 2, 4, 4, 3353)
    assert len(np.unique(labels)) == 2
    assert silhouette == max(row["silhouette"] for row in candidates)
    assert [row["k"] for row in candidates] == [2, 3, 4]
    labels, silhouette, candidates = select_baseline(np.zeros((6, 2)), method, 2, 4, 4, 3353)
    if method == "kmeans":
        assert silhouette is None and candidates == []
        assert len(np.unique(labels)) == 1
    else:
        assert silhouette == 0.0
        assert len(np.unique(labels)) == 2  # deterministic smaller-K tie rule


def test_external_metrics_are_null_without_labels_and_brier_off_diagonal():
    labels = np.array([0, 0, 1])
    pairs = np.array([[1, 0.8, 0.1], [0.8, 1, 0.2], [0.1, 0.2, 1]])
    assert external_metrics(labels, pairs, np.array(["", "", ""])) == {"ari": None, "nmi": None, "brier": None}
    metrics = external_metrics(labels, pairs, np.array(["A", "A", "B"]))
    assert metrics["ari"] == 1 and metrics["nmi"] == 1
    assert metrics["brier"] == pytest.approx((0.2 ** 2 + 0.1 ** 2 + 0.2 ** 2) / 3)
    with pytest.raises(ValueError):
        external_metrics(labels, pairs, np.array(["A", "", "B"]))


def prepare_fixture(path, labeled=True):
    rng = np.random.default_rng(3353)
    x = np.concatenate([rng.normal(0, 0.1, (3, 4)), rng.normal(3, 0.1, (3, 4))])
    distances = squareform(pdist(x))
    upper = np.triu_indices(6, 1)
    values = np.exp(-distances[upper])
    values -= values.mean()
    scores = np.zeros((6, 6))
    scores[upper] = values
    scores[(upper[1], upper[0])] = values
    np.savez(path, scores=scores, log_expression=x, distances=distances,
             sample_ids=np.array([f"SYNTHETIC_{i}" for i in range(6)]),
             case_ids=np.array([f"CASE_{i}" for i in range(6)]),
             labels=np.array(["A"] * 3 + ["B"] * 3) if labeled else np.array([""] * 6),
             feature_ids=np.array([f"g{i}" for i in range(4)]), gene_symbols=np.array([f"GENE{i}" for i in range(4)]))
    path.with_suffix(".json").write_text(json.dumps({"kernel": "literal", "source": "synthetic unit-test fixture; NOT TCGA"}))
    return {"seed": 3353, "max_exact_items": 12,
            "settings": {"fixture": {"kernel": "literal", "temperature": 0.5}},
            "evaluation": {"gumbel_samples": 12, "posterior_samples": 24, "baseline_k_min": 2, "baseline_k_max": 4, "baseline_n_init": 3}}


def test_cli_all_artifacts_and_no_false_real_data_claim(tmp_path):
    path = tmp_path / "fixture.npz"
    config = prepare_fixture(path)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    output = tmp_path / "evaluation"
    process = subprocess.run([sys.executable, "-m", "greenberg_clustering.evaluation", "--prepared", str(path), "--config", str(config_path), "--setting", "fixture", "--dataset", "synthetic_unit_fixture", "--output-dir", str(output)],
                             cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(process.stdout)["artifacts_validated"]
    report = validate_artifacts(output, 6)
    assert report["dataset"] == "synthetic_unit_fixture"
    assert report["kernel_metadata_verified"]
    assert report["external_labels_available"]
    for name, row in report["methods"].items():
        assert row["map_energy_regret"] >= 0
        assert row["ari"] is not None and row["nmi"] is not None and row["brier"] is not None
        assert row["seconds"] >= 0
    assert report["methods"]["exact"]["pairwise_rmse_vs_exact"] == 0
    assert report["methods"]["perturb_map"]["map_log_energy"] is None
    assert "NOT exact" in report["methods"]["perturb_map"]["sampling_convention"]
    baseline = np.loadtxt(output / "pairwise_kmeans.csv", delimiter=",")
    assert np.any(baseline == 0)  # no fabricated epsilon
    rows = pd.read_csv(output / "method_metrics.csv")
    assert len(rows) == 8
    assert len(pd.read_csv(output / "pairwise_comparison.csv")) == 15


def test_unlabeled_evaluation_and_prepared_validation(tmp_path):
    path = tmp_path / "fixture.npz"
    config = prepare_fixture(path, labeled=False)
    report = evaluate(path, config, "fixture", "synthetic_unlabeled_fixture", tmp_path / "output")
    assert not report["external_labels_available"]
    for row in report["methods"].values():
        assert row["ari"] is None and row["nmi"] is None and row["brier"] is None
    with pytest.raises(ValueError, match="kernel"):
        config["settings"]["fixture"]["kernel"] = "median_sd"
        evaluate(path, config, "fixture", "synthetic_fixture", tmp_path / "bad")
    data = load_prepared(path)
    data["distances"][0, 1] += 1
    np.savez(tmp_path / "invalid.npz", **data)
    with pytest.raises(ValueError, match="distances"):
        load_prepared(tmp_path / "invalid.npz")
