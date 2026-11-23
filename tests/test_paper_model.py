"""Independent finite-partition oracles for the declared paper-figure profile."""
from itertools import combinations
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import logsumexp

from greenberg_clustering.core import ClusterTrellis
from greenberg_clustering.paper_model import (
    _map_engine,
    fit_paper,
    perturb_and_map,
    perturb_and_map_details,
    preprocess_expression,
)


def partitions(n):
    """Enumerate restricted-growth label strings, NOT a subset-DP recurrence."""
    def visit(labels, maximum):
        if len(labels) == n:
            yield tuple(sum(1 << i for i, label in enumerate(labels) if label == k)
                        for k in range(maximum + 1))
        else:
            for label in range(maximum + 2):
                yield from visit(labels + [label], max(maximum, label))
    yield from visit([0], 0)


def energy(scores, partition):
    total = 0.0
    for block in partition:
        members = [i for i in range(len(scores)) if block & (1 << i)]
        total += sum(scores[i, j] for i, j in combinations(members, 2))
    return total


def symmetric_scores(n, seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, n))
    matrix = (matrix + matrix.T) / 2
    np.fill_diagonal(matrix, 0)
    return matrix


def test_preprocessing_independent_raw_variance_log_and_distance():
    # Columns 0/2 tie; column 1 is constant. Raw variance, not log variance,
    # makes the high-range final column win despite its relative variation.
    x = np.array([[0., 3., 0., 1000.], [2., 3., 2., 1001.], [4., 3., 4., 1008.]])
    original = x.copy()
    actual = preprocess_expression(x, top_genes=3, epsilon=0.25)
    means = [sum(row[j] for row in x) / len(x) for j in range(x.shape[1])]
    variances = [sum((row[j] - means[j]) ** 2 for row in x) / len(x)
                 for j in range(x.shape[1])]
    selected = sorted(range(x.shape[1]), key=lambda j: -variances[j])[:3]
    assert selected == [3, 0, 2]
    np.testing.assert_array_equal(actual.selected_indices, selected)
    logs = np.array([[np.log(row[j] + .25) for j in selected] for row in x])
    np.testing.assert_array_equal(actual.log_expression, logs)
    distances = {(i, j): float(np.sqrt(sum((logs[i, k] - logs[j, k]) ** 2
                                         for k in range(len(selected)))))
                 for i, j in combinations(range(len(x)), 2)}
    center = sum(distances.values()) / len(distances)
    expected = np.zeros((len(x), len(x)))
    for (i, j), d in distances.items():
        expected[i, j] = expected[j, i] = -d + center
    np.testing.assert_allclose(actual.scores, expected, rtol=1e-14, atol=1e-14)
    assert abs(actual.scores[np.triu_indices(3, 1)].mean()) < 1e-14
    assert actual.metadata["epsilon"] == .25
    assert actual.metadata["log_base"] == "e"
    assert actual.metadata["additional_scaling"] == "none"
    assert actual.metadata["variance_ddof"] == 0
    json.dumps(actual.metadata, allow_nan=False)
    np.testing.assert_array_equal(x, original)
    # Explicitly distinguish centered exp(-d), and a unit-SD transformation.
    transformed = np.exp(-np.array(list(distances.values())))
    transformed -= transformed.mean()
    assert not np.allclose(actual.scores[np.triu_indices(3, 1)], transformed)
    assert not np.isclose(actual.scores[np.triu_indices(3, 1)].std(), 1)


def test_preprocessing_degenerate_inputs_and_stable_selection():
    all_zero = preprocess_expression(np.zeros((3, 5)), top_genes=2)
    np.testing.assert_array_equal(all_zero.selected_indices, [0, 1])
    np.testing.assert_array_equal(all_zero.scores, np.zeros((3, 3)))
    np.testing.assert_array_equal(all_zero.log_expression, np.full((3, 2), np.log(1e-8)))
    singleton = preprocess_expression([[0., 7.]])
    np.testing.assert_array_equal(singleton.scores, [[0.]])
    np.testing.assert_array_equal(singleton.selected_indices, [0, 1])
    assert singleton.metadata["n_selected_features"] == 2
    assert perturb_and_map(singleton.scores, n_samples=3) == [(1,)] * 3
    assert fit_paper(singleton.scores).log_partition == 0


@pytest.mark.parametrize("x", [[], [[]], np.empty((0, 2)), [1., 2.],
    [[[1.]]], [[np.nan]], [[np.inf]], [[-1.]]])
def test_invalid_expression(x):
    with pytest.raises(ValueError):
        preprocess_expression(x)


@pytest.mark.parametrize("top", [0, -1, 1.5, True, np.bool_(True)])
def test_invalid_top_genes(top):
    with pytest.raises(ValueError):
        preprocess_expression([[1.]], top_genes=top)


@pytest.mark.parametrize("eps", [0., -1., np.nan, np.inf, True, "1e-8"])
def test_invalid_epsilon(eps):
    with pytest.raises(ValueError):
        preprocess_expression([[1.]], epsilon=eps)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_exact_within_model_matches_full_partition_enumeration(n):
    scores = symmetric_scores(n, 200 + n)
    temperature = .7
    trellis = fit_paper(scores, temperature=temperature)
    assert isinstance(trellis, ClusterTrellis)
    all_partitions = list(partitions(n))
    values = np.array([energy(scores, p) / temperature for p in all_partitions])
    expected_z = logsumexp(values)
    assert trellis.log_partition == pytest.approx(expected_z, abs=1e-12)
    assert trellis.map_clustering().log_energy == pytest.approx(values.max(), abs=1e-12)
    assert energy(scores, trellis.map_clustering().masks) / temperature == pytest.approx(values.max())
    for mask in range(1, 1 << n):
        assert trellis.log_energy(mask) == pytest.approx(energy(scores, (mask,)) / temperature)
        logs = [value for p, value in zip(all_partitions, values) if mask in p]
        assert trellis.cluster_marginal(mask) == pytest.approx(np.exp(logsumexp(logs) - expected_z))
    assert sum(np.exp(trellis.log_probability(p)) for p in all_partitions) == pytest.approx(1)


def test_within_not_within_minus_across():
    scores = np.array([[0., 1.], [1., 0.]])
    actual = fit_paper(scores)
    assert actual.log_energy(1) == 0
    assert actual.log_energy(3) == 1
    assert actual.pairwise_marginals()[0, 1] == pytest.approx(np.exp(1) / (1 + np.exp(1)))
    assert actual.log_partition == pytest.approx(ClusterTrellis.from_pairwise(scores).log_partition)


def test_exact_seed_noise_convention_and_no_centering():
    scores = symmetric_scores(4, 2)
    result = perturb_and_map_details(scores, n_samples=5, seed=2018, temperature=2.5)
    fixed_first = [0.40306914836082836, 1.6218723023140493, -0.8816150653624906,
                   -1.5733730939509605, 1.9006356765210672, 1.5983743575483251]
    np.testing.assert_array_equal(result.noises[0], fixed_first)
    rng = np.random.default_rng(2018)
    np.testing.assert_array_equal(result.noises, np.array([rng.gumbel(0, 1, 6) for _ in range(5)]))
    assert result.samples == perturb_and_map(scores, n_samples=5, seed=2018, temperature=2.5)
    assert result.metadata["exact_posterior_samples"] is False
    assert not np.isclose(result.noises[0].mean(), 0)
    upper = np.triu_indices(4, 1)
    for sample, noise, value in zip(result.samples, result.noises, result.perturbed_map_log_energies):
        perturbed = scores / 2.5
        perturbed[upper] += noise
        perturbed[(upper[1], upper[0])] = perturbed[upper]
        oracle = max(energy(perturbed, p) for p in partitions(4))
        assert value == pytest.approx(oracle)
        assert energy(perturbed, sample) == pytest.approx(oracle)
        core = fit_paper(perturbed).map_clustering()
        assert sample == core.masks
        assert value == pytest.approx(core.log_energy)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_perturbed_maps_against_independent_enumeration(n):
    scores = symmetric_scores(n, 40 + n)
    details = perturb_and_map_details(scores, n_samples=11, seed=19, temperature=.3)
    all_partitions = list(partitions(n))
    upper = np.triu_indices(n, 1)
    for sample, noise in zip(details.samples, details.noises):
        perturbed = scores / .3
        perturbed[upper] += noise
        perturbed[(upper[1], upper[0])] = perturbed[upper]
        assert energy(perturbed, sample) == pytest.approx(max(energy(perturbed, p) for p in all_partitions))
        covered = 0
        for block in sample:
            assert isinstance(block, int) and block > 0
            assert not covered & block
            covered |= block
        assert covered == (1 << n) - 1


def test_accelerator_ties_cache_and_production_core_check():
    for n in (1, 4, 8, 12):
        engine = _map_engine(n)
        assert engine is _map_engine(n)
        actual, value = engine.solve(np.zeros(n * (n - 1) // 2))
        assert actual == tuple(1 << i for i in range(n))
        assert value == 0
    scores = symmetric_scores(7, 481)
    engine = _map_engine(7)
    partition, value = engine.solve(scores[engine.upper])
    reference = fit_paper(scores).map_clustering()
    assert partition == reference.masks
    assert value == pytest.approx(reference.log_energy)
    assert len(perturb_and_map(np.zeros((12, 12)), n_samples=2)) == 2
    with pytest.raises(ValueError, match="12"):
        perturb_and_map(np.zeros((13, 13)), n_samples=1)
    with pytest.raises(ValueError, match="safety"):
        fit_paper(np.zeros((3, 3)), max_items=2)


def test_empirical_zeros_remain_zeros():
    scores = np.full((4, 4), -1e6)
    np.fill_diagonal(scores, 0)
    samples = perturb_and_map(scores, n_samples=4)
    assert samples == [(1, 2, 4, 8)] * 4
    probability_same = sum(any(block & 1 and block & 2 for block in p) for p in samples) / len(samples)
    assert probability_same == 0


@pytest.mark.parametrize("scores", [[], [[]], [[0., 1.]], [[np.nan]], [[np.inf]],
    [[1.]], [[0., 1.], [2., 0.]]])
def test_invalid_scores(scores):
    for fn in (fit_paper, perturb_and_map):
        with pytest.raises(ValueError):
            fn(scores)


@pytest.mark.parametrize("temperature", [0., -1., np.inf, np.nan, True, "1"])
def test_invalid_temperature(temperature):
    for fn in (fit_paper, perturb_and_map):
        with pytest.raises(ValueError):
            fn([[0.]], temperature=temperature)


@pytest.mark.parametrize("count", [0, -1, 2.5, True, np.bool_(True)])
def test_invalid_sample_count(count):
    with pytest.raises(ValueError):
        perturb_and_map([[0.]], n_samples=count)


@pytest.mark.parametrize("seed", [-1, 1.25, True, "2018"])
def test_invalid_seed(seed):
    with pytest.raises(ValueError):
        perturb_and_map([[0.]], seed=seed)


def test_numeric_overflow_rejected():
    with pytest.raises(ValueError, match="variance"):
        preprocess_expression([[0.], [1e308]])
    scores = np.array([[0., 1e308], [1e308, 0.]])
    with pytest.raises(ValueError, match="overflow"):
        perturb_and_map(scores, n_samples=1, temperature=1e-308)


def test_no_optional_dependencies_imported():
    code = """
import sys
import greenberg_clustering.paper_model as paper
assert paper.fit_paper([[0.]]).log_partition == 0
assert paper.perturb_and_map([[0.]], n_samples=1) == [(1,)]
for name in ('sklearn', 'pandas', 'matplotlib', 'yaml', 'snakemake', 'clustering_reproduction.evaluation'):
    assert not any(module == name or module.startswith(name + '.') for module in sys.modules), name
print('pure NumPy/SciPy import and execution verified')
"""
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True,
                            cwd=Path(os.environ.get("TMPDIR", Path.home())), check=True)
    assert "verified" in result.stdout
