"""Independent cut enumeration and guarded scalable-inference regression tests."""
import math
from collections import Counter

import numpy as np
import pytest
from scipy.special import logsumexp

from greenberg_clustering import core
from greenberg_clustering.core import TreeTrellis, correlation_log_energies, indices
from greenberg_clustering.large import (
    RestrictedTreeModel, build_hierarchy, fit_hierarchy, fit_restricted,
)
from greenberg_clustering.supports import hierarchical_tree


def random_scores(n, seed=17):
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=(n, n))
    scores = (scores + scores.T) / 2
    np.fill_diagonal(scores, 0)
    return scores


def set_partitions(n):
    """Enumerate unrestricted set partitions, independently of tree recurrence."""
    partitions = [()]
    for i in range(n):
        bit = 1 << i
        extended = []
        for partition in partitions:
            extended.append((*partition, bit))
            for j in range(len(partition)):
                extended.append((*partition[:j], partition[j] | bit, *partition[j + 1:]))
        partitions = extended
    return partitions


def cut_oracle(model):
    partitions = [p for p in set_partitions(model.n_items)
                  if all(c in model.energies for c in p)]
    weights = np.array([sum(model.energies[c] for c in p) for p in partitions])
    log_z = float(logsumexp(weights))
    probabilities = np.exp(weights - log_z)
    block = {s: 0.0 for s in model.energies}
    pairs = np.zeros((model.n_items, model.n_items))
    for partition, probability in zip(partitions, probabilities):
        for mask in partition:
            block[mask] += probability
            ix = indices(mask)
            pairs[np.ix_(ix, ix)] += probability
    return partitions, weights, log_z, probabilities, block, pairs


def assert_partition(partition, n):
    union = 0
    for mask in partition:
        assert mask > 0
        assert not union & mask
        union |= mask
    assert union == (1 << n) - 1


@pytest.mark.parametrize("n", range(9))
@pytest.mark.parametrize("temperature", [0.07, 0.7, 1.0, 9.0])
def test_dense_average_hierarchy_equivalence(n, temperature):
    scores = random_scores(n, seed=100 + n)
    dense = correlation_log_energies(scores, temperature=temperature)
    expected = hierarchical_tree(scores, dense)
    actual = fit_hierarchy(scores, temperature=temperature)
    assert actual.n_items == n
    assert actual.support_node_count == (2 * n - 1 if n else 0)
    assert actual.children == expected.children
    for mask, energy in actual.energies.items():
        assert energy == pytest.approx(dense[mask], abs=2e-12)
    assert actual.log_partition == pytest.approx(expected.log_partition, abs=2e-12)
    assert actual.map_clustering().log_energy == pytest.approx(
        expected.map_clustering().log_energy, abs=2e-12)
    assert actual.cluster_marginals() == pytest.approx(expected.cluster_marginals(), abs=2e-12)
    np.testing.assert_allclose(actual.pairwise_marginals(), expected.pairwise_marginals(), atol=2e-12)
    assert actual.expected_clusters == pytest.approx(sum(expected.cluster_marginals().values()))


@pytest.mark.parametrize("n", range(8))
@pytest.mark.parametrize("method", ["average", "complete"])
def test_independent_unrestricted_partition_filter_oracle(n, method):
    model = fit_hierarchy(random_scores(n, seed=n * 13), temperature=0.83, method=method)
    partitions, weights, log_z, probabilities, blocks, pairs = cut_oracle(model)
    assert model.log_partition == pytest.approx(log_z, abs=2e-12)
    assert sum(probabilities) == pytest.approx(1.0)
    assert model.cluster_marginals() == pytest.approx(blocks, abs=2e-12)
    np.testing.assert_allclose(model.pairwise_marginals(), pairs, atol=2e-12)
    assert model.expected_clusters == pytest.approx(
        sum(len(p) * q for p, q in zip(partitions, probabilities)))
    result = model.map_clustering()
    assert_partition(result.masks, n)
    assert result.log_energy == pytest.approx(max(weights))
    assert result.log_probability == pytest.approx(max(weights) - log_z)
    for partition, probability in zip(partitions, probabilities):
        assert math.exp(model.log_probability(partition)) == pytest.approx(probability)
    # Per-item block coverage is an independent normalization check.
    for i in range(n):
        assert sum(p for s, p in blocks.items() if s & (1 << i)) == pytest.approx(1.0)


def test_hierarchy_uses_only_internal_edge_weights():
    scores = np.array([[0.,3.,-5.,2.],[3.,0.,4.,-7.],
                       [-5.,4.,0.,1.],[2.,-7.,1.,0.]])
    temperature = .4
    model = fit_hierarchy(scores,temperature=temperature)
    for mask,energy in model.energies.items():
        members = indices(mask)
        internal = sum(scores[i,j] for i in members for j in members if i<j)
        assert energy == pytest.approx(internal/temperature)
    for i in range(4):
        assert model.energies[1 << i] == 0
    for partition in set_partitions(4):
        if all(mask in model.energies for mask in partition):
            assignment = {i:k for k,mask in enumerate(partition) for i in indices(mask)}
            direct = sum(scores[i,j] for i in range(4) for j in range(i+1,4)
                         if assignment[i] == assignment[j]) / temperature
            assert sum(model.energies[mask] for mask in partition) == pytest.approx(direct)


def test_zero_score_cut_distribution_is_not_full_posterior():
    model = fit_hierarchy(np.zeros((4, 4)))
    partitions, _, log_z, _, _, _ = cut_oracle(model)
    assert model.log_partition == pytest.approx(math.log(len(partitions)))
    assert len(partitions) < len(set_partitions(4))
    assert model.log_probability((0b0101, 0b1010)) == -math.inf


def test_sampling_matches_cut_posterior_and_is_seeded():
    model = fit_hierarchy(random_scores(5), temperature=2)
    partitions, _, _, probabilities, _, _ = cut_oracle(model)
    samples = model.sample(25000, seed=12)
    counts = Counter(tuple(sorted(p)) for p in samples)
    for p in samples:
        assert_partition(p, 5)
    for p, expected in zip(partitions, probabilities):
        assert counts[tuple(sorted(p))] / len(samples) == pytest.approx(expected, abs=0.014)
    assert model.sample(30, seed=5) == model.sample(30, seed=5)
    assert model.sample(0, seed=3) == []


def test_forbidden_blocks_and_impossible_subtrees():
    # Root has valid stop, but splitting is forbidden by a missing leaf mass.
    model = RestrictedTreeModel(TreeTrellis(2, {1: -math.inf, 2: 4., 3: 9.}, {3: (1, 2)}))
    assert model.log_partition == 9
    assert model.cluster_marginals() == {3: 1., 1: 0., 2: 0.}
    np.testing.assert_array_equal(model.pairwise_marginals(), np.ones((2, 2)))
    assert model.sample(20, seed=1) == [(3,)] * 20
    assert model.log_probability((1, 2)) == -math.inf
    # Conversely, a forbidden stop forces the unique split.
    model = RestrictedTreeModel(TreeTrellis(2, {1: 2., 2: 4., 3: -math.inf}, {3: (1, 2)}))
    assert model.expected_clusters == 2
    assert model.sample(10, seed=5) == [(1, 2)] * 10
    np.testing.assert_array_equal(model.pairwise_marginals(), np.eye(2))
    impossible = RestrictedTreeModel(TreeTrellis(1, {1: -math.inf}, {}))
    assert impossible.log_partition == -math.inf
    for operation in [impossible.map_clustering, impossible.cluster_marginals,
                      impossible.pairwise_marginals, impossible.sample]:
        with pytest.raises(ValueError, match="positive-energy"):
            operation()


def test_multi_item_leaves_and_nonbinary_tree():
    model = RestrictedTreeModel(TreeTrellis(4, {3: 0., 4: 0., 8: 0., 15: 0.},
                                          {15: (3, 4, 8)}))
    assert model.expected_clusters == 2
    pairs = model.pairwise_marginals()
    assert pairs[0, 1] == 1
    assert pairs[0, 2] == 0.5
    assert model.log_partition == pytest.approx(math.log(2))
    assert model.cluster_marginal(5) == 0
    assert model.log_energy(5) == -math.inf


def test_empty_singleton_and_integration_aliases():
    for fit in (fit_hierarchy, build_hierarchy, fit_restricted):
        model = fit(np.empty((0, 0)))
        assert model.log_partition == 0
        assert model.support_node_count == 0
        assert model.expected_clusters == 0
        assert model.map_clustering().masks == ()
        assert model.sample(3, seed=1) == [(), (), ()]
        assert model.cluster_marginals() == {}
        assert model.pairwise_marginals().shape == (0, 0)
        assert model.log_probability(()) == 0
        one = fit(np.zeros((1, 1)))
        assert one.support_node_count == 1
        assert one.expected_clusters == 1
        assert one.map_clustering().masks == (1,)
        assert one.sample(3, seed=1) == [(1,), (1,), (1,)]
        np.testing.assert_array_equal(one.pairwise_marginals(), [[1.]])
        assert one.fit() is one


@pytest.mark.parametrize("scores", [[], [1, 2], np.zeros((2, 3)), [[1.]],
    [[0., 1.], [2., 0.]], [[0., np.nan], [np.nan, 0.]],
    [[0., np.inf], [np.inf, 0.]]])
def test_invalid_matrices(scores):
    with pytest.raises(ValueError):
        fit_hierarchy(scores)


@pytest.mark.parametrize("temperature", [0, -1, math.nan, math.inf, -math.inf])
def test_invalid_temperatures(temperature):
    with pytest.raises(ValueError, match="temperature"):
        fit_hierarchy(np.zeros((2, 2)), temperature=temperature)


@pytest.mark.parametrize("method", ["ward", "centroid", "median", "unknown", "single"])
def test_invalid_linkage(method):
    with pytest.raises(ValueError, match="method"):
        fit_hierarchy(np.zeros((2, 2)), method=method)


def test_invalid_partitions_and_sampling_arguments():
    model = fit_hierarchy(random_scores(3))
    for partition in [(1, 1, 6), (1,), (0, 7), (8,), (-1,)]:
        with pytest.raises(ValueError):
            model.log_probability(partition)
    with pytest.raises(TypeError):
        model.cluster_marginal(True)
    for value in [1.2, True]:
        with pytest.raises(TypeError):
            model.sample(value)
    with pytest.raises(ValueError):
        model.sample(-1)


@pytest.mark.parametrize("n, method", [(500, "average"), (1000, "complete")])
def test_large_no_powerset_or_full_trellis(monkeypatch, n, method):
    def forbidden(*args, **kwargs):
        raise AssertionError("full powerset inference must never be called")
    monkeypatch.setattr(core, "correlation_log_energies", forbidden)
    monkeypatch.setattr(core.ClusterTrellis, "__init__", forbidden)
    monkeypatch.setattr(core.ClusterTrellis, "from_function", forbidden)
    scores = random_scores(n, seed=127)
    model = fit_hierarchy(scores, temperature=20, method=method)
    assert model.support_node_count == 2 * n - 1
    assert len(model.children) == n - 1
    assert len(model.tree.energies) == 2 * n - 1
    assert math.isfinite(model.log_partition)
    pairs = model.pairwise_marginals()
    assert pairs.shape == (n, n)
    assert np.isfinite(pairs).all()
    assert pairs.min() >= 0
    assert pairs.max() <= 1
    np.testing.assert_array_equal(pairs, pairs.T)
    np.testing.assert_array_equal(np.diag(pairs), np.ones(n))
    assert 1 <= model.expected_clusters <= n
    for partition in model.sample(3, seed=99):
        assert_partition(partition, n)
        assert model.log_probability(partition) <= 0
    diagnostic = model.summary()
    assert diagnostic["n_items"] == n
    assert diagnostic["support_node_count"] == 2 * n - 1
    assert diagnostic["restricted_to_hierarchy"] is True
    assert all(math.isfinite(t) and t >= 0 for t in diagnostic["timings"].values())


def test_sharp_500_sample_posterior_normalization():
    n = 500
    groups = np.arange(n) // 100
    scores = np.where(groups[:, None] == groups[None, :], 100., -100.)
    np.fill_diagonal(scores, 0)
    model = fit_hierarchy(scores, temperature=0.001)
    pairs = model.pairwise_marginals()
    np.testing.assert_array_equal(pairs, groups[:, None] == groups[None, :])
    assert model.expected_clusters == 5
    assert model.map_clustering().log_probability == 0
    assert all(len(p) == 5 for p in model.sample(5, seed=3))
    blocks = model.cluster_marginals()
    for i in range(n):
        assert math.fsum(p for s, p in blocks.items() if s & (1 << i)) == 1


def test_probability_violations_raise_instead_of_hiding_by_clipping():
    model = fit_hierarchy(np.zeros((2, 2)))
    model._cluster_logs = {1: np.longdouble(0), 2: np.longdouble(0),
                           3: np.longdouble(0.01)}
    with pytest.raises(FloatingPointError, match="normalization"):
        model.cluster_marginals()
    with pytest.raises(FloatingPointError, match="normalization"):
        model.pairwise_marginals()


def test_huge_common_log_offsets_keep_local_probabilities_normalized():
    # float64 absolute logZ loses log(2) at this scale; local transitions must
    # still resolve the two equal-weight cuts and never return both with mass 1.
    model = RestrictedTreeModel(TreeTrellis(2, {1: 5e19, 2: 5e19, 3: 1e20}, {3: (1, 2)}))
    assert model.cluster_marginals() == {3: 0.5, 1: 0.5, 2: 0.5}
    assert model.expected_clusters == 1.5
    np.testing.assert_array_equal(model.pairwise_marginals(), [[1., 0.5], [0.5, 1.]])
    assert model.log_probability((3,)) == pytest.approx(-math.log(2))
    assert model.log_probability((1, 2)) == pytest.approx(-math.log(2))


def test_overflow_is_explicit():
    with pytest.raises((ValueError, OverflowError), match="overflow|range"):
        fit_hierarchy([[0., 1e308], [1e308, 0.]], temperature=1e-308)
