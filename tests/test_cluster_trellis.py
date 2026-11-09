"""Independent exhaustive checks of the compact clustering trellises.

The oracle inserts successive observations into existing blocks or a new block.
It does not use the production anchored-subset recurrence, its candidates, or
its internal tables. Tree cuts are filtered from these same set partitions,
not computed by the production stop-or-split recurrence.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np
import pytest

# Support both `pytest` and `python -m pytest` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from greenberg_clustering import (  # noqa: E402
    ClusterTrellis,
    TreeTrellis,
    bitmask,
    correlation_log_energies,
    indices,
)


NEG_INF = -math.inf


@lru_cache(maxsize=None)
def partitions(mask: int) -> tuple[tuple[int, ...], ...]:
    """Enumerate each unordered set partition once by element insertion."""
    elements = tuple(i for i in range(mask.bit_length()) if mask & (1 << i))
    result = [()]
    for item in elements:
        bit = 1 << item
        next_result = []
        for blocks in result:
            for pos in range(len(blocks)):
                replacement = blocks[:pos] + (blocks[pos] | bit,) + blocks[pos + 1:]
                next_result.append(replacement)
            next_result.append(blocks + (bit,))
        result = next_result
    return tuple(result)


def logsum(values) -> float:
    values = tuple(values)
    if not values or max(values) == NEG_INF:
        return NEG_INF
    maximum = max(values)
    return maximum + math.log(math.fsum(math.exp(x - maximum) for x in values))


def oracle(mask, energies, allowed=None):
    candidates = partitions(mask)
    if allowed is not None:
        candidates = tuple(p for p in candidates if all(c in allowed for c in p))
    values = {p: math.fsum(energies[c] for c in p)
              if all(energies[c] != NEG_INF for c in p) else NEG_INF
              for p in candidates}
    z = logsum(values.values())
    probabilities = {p: math.exp(value - z) if value != NEG_INF else 0.0
                     for p, value in values.items()} if z != NEG_INF else {}
    return values, z, probabilities


def canonical(partition):
    return tuple(sorted(partition))


def assert_valid_partition(partition, full):
    seen = 0
    for block in partition:
        assert isinstance(block, (int, np.integer))
        assert 0 < block <= full
        assert not seen & block
        seen |= block
    assert seen == full


def assert_map(model, values, z):
    result = model.map_clustering()
    assert_valid_partition(result.masks, model.full_mask)
    by_partition = {canonical(p): value for p, value in values.items()}
    assert canonical(result.masks) in by_partition
    assert result.log_energy == pytest.approx(max(values.values()), abs=2e-10)
    assert by_partition[canonical(result.masks)] == pytest.approx(result.log_energy)
    assert result.log_probability == pytest.approx(result.log_energy - z, abs=2e-10)
    assert result.clusters == tuple(tuple(i for i in range(model.n_items)
                                          if block & (1 << i))
                                    for block in result.masks)


def assert_distribution(model, energies, *, allowed=None):
    values, z, probs = oracle(model.full_mask, energies, allowed)
    assert model.log_partition == pytest.approx(z, abs=2e-10)
    assert_map(model, values, z)
    marginals = model.cluster_marginals()
    expected_keys = set(allowed) if allowed is not None else set(range(1, model.full_mask + 1))
    assert set(marginals) == expected_keys
    for block in range(1, model.full_mask + 1):
        exact = math.fsum(p for partition, p in probs.items() if block in partition)
        together = math.fsum(p for partition, p in probs.items()
                             if any(c & block == block for c in partition))
        assert model.cluster_marginal(block) == pytest.approx(exact, abs=2e-11)
        # Sum in log space: valid events may have probabilities too tiny to
        # represent as floats, without their log probability being -inf.
        exact_log = logsum(value for partition, value in values.items()
                           if block in partition) - z
        assert model.cluster_log_marginal(block) == pytest.approx(exact_log, abs=2e-10)
        if block in marginals:
            assert marginals[block] == pytest.approx(exact, abs=2e-11)
        assert model.together_marginal(block) == pytest.approx(together, abs=2e-11)
    pairwise = model.pairwise_marginals()
    assert pairwise.shape == (model.n_items, model.n_items)
    expected = np.zeros_like(pairwise)
    for i in range(model.n_items):
        for j in range(model.n_items):
            expected[i, j] = math.fsum(p for partition, p in probs.items()
                                      if any(c & (1 << i) and c & (1 << j) for c in partition))
    np.testing.assert_allclose(pairwise, expected, rtol=1e-10, atol=2e-11)
    for partition, value in values.items():
        assert model.log_probability(partition) == pytest.approx(value - z, abs=2e-10)
        assert model.log_probability(reversed(partition)) == pytest.approx(value - z, abs=2e-10)
    assert math.fsum(math.exp(model.log_probability(p)) for p in values) == pytest.approx(1.0)
    return probs


@pytest.mark.parametrize("n,bell", [(0, 1), (1, 1), (2, 2), (3, 5), (4, 15),
                                    (5, 52), (6, 203), (7, 877), (8, 4140)])
def test_uniform_energies_bell_numbers_and_independent_enumerator(n, bell):
    full = (1 << n) - 1
    enumerated = partitions(full)
    assert len(enumerated) == bell
    assert len({canonical(p) for p in enumerated}) == bell
    model = ClusterTrellis(np.zeros(1 << n))
    assert model.log_energy(0) == NEG_INF
    assert model.log_partition == pytest.approx(math.log(bell))
    assert_map(model, {p: 0.0 for p in enumerated}, math.log(bell))
    for p in enumerated:
        assert model.log_probability(p) == pytest.approx(-math.log(bell))


@pytest.mark.parametrize("n", range(7))
@pytest.mark.parametrize("seed", [17, 243, 992])
def test_random_dense_distribution_against_exhaustive_insertion_oracle(n, seed):
    rng = np.random.default_rng(seed)
    energies = rng.normal(0, 2.0, 1 << n)
    model = ClusterTrellis(energies)
    assert model.n_items == n
    assert model.full_mask == (1 << n) - 1
    assert model.n_vertices == (1 << n) - 1
    assert not model.is_sparse
    assert model.fit() is model
    assert model.fit() is model
    assert_distribution(model, energies)
    for subset in range(1 << n):
        _, expected_z, _ = oracle(subset, energies)
        assert model.subset_log_partition(subset) == pytest.approx(expected_z, abs=2e-10)


@pytest.mark.parametrize("seed", [3, 91, 710])
def test_random_forbidden_clusters(seed):
    rng = np.random.default_rng(seed)
    n = 6
    energies = rng.normal(size=1 << n)
    energies[rng.random(1 << n) < 0.5] = NEG_INF
    # Ensure at least the all-singleton partition is possible.
    for i in range(n):
        energies[1 << i] = rng.normal()
    assert_distribution(ClusterTrellis(energies), energies)


@pytest.mark.parametrize("energies", [
    [0, 1000, 1000, -1000, 1000, -1000, -1000, -1000],
    [0, -1000, -1000, -1000, -1000, -1000, -1000, 1000],
    [0, -1000, -1000, -2000],
    [0, 1000, 1000, 2000],
    [0, NEG_INF, NEG_INF, 900],
    [0, -900, -900, NEG_INF],
])
def test_extreme_energies_stable_normalization(energies):
    model = ClusterTrellis(energies)
    assert math.isfinite(model.log_partition)
    assert_distribution(model, energies)
    samples = model.sample(12, seed=101)
    for partition in samples:
        assert_valid_partition(partition, model.full_mask)
        assert math.isfinite(model.log_probability(partition))


@pytest.mark.parametrize("kind", ["dense", "sparse", "tree"])
def test_impossible_distribution_rejects_normalized_queries(kind):
    if kind == "dense":
        model = ClusterTrellis([0, NEG_INF, NEG_INF, NEG_INF])
    elif kind == "sparse":
        model = ClusterTrellis.sparse(2, {3: NEG_INF})
    else:
        model = TreeTrellis(2, {3: NEG_INF, 1: NEG_INF, 2: 0}, {3: (1, 2)})
    assert model.log_partition == NEG_INF
    queries = [model.map_clustering, model.cluster_marginals, model.pairwise_marginals]
    if kind != "tree":
        assert model.subset_log_partition(0) == 0
        queries += [lambda: model.log_probability((3,)), lambda: model.cluster_marginal(3),
                    lambda: model.cluster_log_marginal(3), lambda: model.together_marginal(3),
                    lambda: model.sample(1, seed=0), lambda: model.sample(0, seed=0)]
    for query in queries:
        with pytest.raises(ValueError, match="valid|undefined"):
            query()


@pytest.mark.parametrize("kind", ["dense", "sparse", "tree"])
def test_empty_set_has_one_empty_partition(kind):
    if kind == "dense":
        model = ClusterTrellis([123.0])
    elif kind == "sparse":
        model = ClusterTrellis.sparse(0, {})
    else:
        model = TreeTrellis(0, {}, {})
    assert model.log_partition == 0
    result = model.map_clustering()
    assert result.masks == result.clusters == ()
    assert result.log_energy == result.log_probability == 0
    assert model.cluster_marginals() == {}
    assert model.pairwise_marginals().shape == (0, 0)
    if kind != "tree":
        assert model.log_probability(()) == 0
        assert model.subset_log_partition(0) == 0
        assert model.sample(3, seed=20) == [(), (), ()]
        assert model.sample(0, seed=20) == []
        with pytest.raises(ValueError):
            model.cluster_marginal(0)


@pytest.mark.parametrize("mask", [0, 1, 2, 3, 31, 128, 341, 1 << 100])
def test_bitmask_roundtrip(mask):
    expected = tuple(i for i in range(mask.bit_length()) if mask & (1 << i))
    assert indices(mask) == expected
    assert bitmask(expected) == mask
    assert bitmask(reversed(expected)) == mask
    if mask < (1 << 63):
        assert indices(np.int64(mask)) == expected


@pytest.mark.parametrize("value", [True, False, 1.0, "1", None])
def test_bitmask_rejects_noninteger_inputs(value):
    with pytest.raises(TypeError):
        indices(value)
    with pytest.raises(TypeError):
        bitmask([value])


@pytest.mark.parametrize("items", [[-1], [0, -1], [2, 2], [0, 1, 0]])
def test_bitmask_rejects_negative_and_duplicate_indices(items):
    with pytest.raises(ValueError):
        bitmask(items)


def test_negative_mask_rejected():
    with pytest.raises(ValueError):
        indices(-1)


@pytest.mark.parametrize("method", ["log_energy", "subset_log_partition", "cluster_marginal",
                                    "cluster_log_marginal", "together_marginal"])
@pytest.mark.parametrize("bad,error", [(-1, ValueError), (8, ValueError), (True, TypeError),
                                       (1.0, TypeError), ("1", TypeError)])
def test_query_mask_validation(method, bad, error):
    model = ClusterTrellis(np.zeros(8))
    with pytest.raises(error):
        getattr(model, method)(bad)


@pytest.mark.parametrize("method", ["cluster_marginal", "cluster_log_marginal", "together_marginal"])
def test_nonempty_event_queries_reject_zero(method):
    with pytest.raises(ValueError):
        getattr(ClusterTrellis(np.zeros(8)), method)(0)


@pytest.mark.parametrize("partition,error", [
    ((), ValueError), ((1, 2), ValueError), ((3, 6), ValueError),
    ((1, 1, 6), ValueError), ((0, 7), ValueError), ((8,), ValueError),
    ((-1,), ValueError), ((True, 6), TypeError), ((1.0, 6), TypeError),
])
def test_partition_probability_validates_cover_disjointness_and_masks(partition, error):
    with pytest.raises(error):
        ClusterTrellis(np.zeros(8)).log_probability(partition)


@pytest.mark.parametrize("energies", [[], [0, 1, 2], [[0, 1], [2, 3]], [0, math.inf], [0, math.nan]])
def test_dense_constructor_validation(energies):
    with pytest.raises(ValueError):
        ClusterTrellis(energies)


@pytest.mark.parametrize("n,error", [(-1, ValueError), (True, TypeError), (2.0, TypeError)])
def test_item_count_validation(n, error):
    with pytest.raises(error):
        ClusterTrellis.from_function(n, lambda _: 0)
    with pytest.raises(error):
        ClusterTrellis.sparse(n, {})
    with pytest.raises(error):
        TreeTrellis(n, {}, {})


def test_safety_limits_and_from_function_callback():
    called = []
    def energy(mask):
        called.append(mask)
        return mask / 7
    model = ClusterTrellis.from_function(3, energy)
    assert called == list(range(1, 8))
    assert_distribution(model, [NEG_INF] + [s / 7 for s in range(1, 8)])
    with pytest.raises(ValueError, match="max_items"):
        ClusterTrellis(np.zeros(8), max_items=2)
    with pytest.raises(ValueError, match="max_items"):
        ClusterTrellis.from_function(3, energy, max_items=2)
    assert called == list(range(1, 8))
    with pytest.raises(ValueError, match="max_items"):
        correlation_log_energies(np.zeros((3, 3)), max_items=2)


def test_dense_constructor_copies_supplied_array():
    source = np.arange(8, dtype=float)
    model = ClusterTrellis(source)
    source[:] = 123
    assert model.log_energy(1) == 1
    assert model.log_energy(0) == NEG_INF


@pytest.mark.parametrize("n", [0, 1, 2, 4, 6])
@pytest.mark.parametrize("temperature", [0.2, 1.0, 3.7])
def test_correlation_objective_matches_explicit_within_minus_across(n, temperature):
    rng = np.random.default_rng(903 + n)
    scores = rng.normal(size=(n, n))
    scores = (scores + scores.T) / 2
    np.fill_diagonal(scores, 0)
    energies = correlation_log_energies(scores, temperature=temperature)
    within_energies = correlation_log_energies(scores, temperature=temperature, objective="within")
    assert energies.shape == (1 << n,)
    assert energies[0] == within_energies[0] == NEG_INF
    for block in range(1, 1 << n):
        inside = math.fsum(scores[i, j] for i in range(n) for j in range(i + 1, n)
                           if block & (1 << i) and block & (1 << j))
        cut = math.fsum(scores[i, j] for i in range(n) for j in range(i + 1, n)
                        if bool(block & (1 << i)) != bool(block & (1 << j)))
        assert energies[block] == pytest.approx((inside - cut / 2) / temperature)
        assert within_energies[block] == pytest.approx(inside / temperature)
    explicit_values = []
    for partition in partitions((1 << n) - 1):
        labels = {i: index for index, block in enumerate(partition)
                  for i in range(n) if block & (1 << i)}
        within = math.fsum(scores[i, j] for i in range(n) for j in range(i + 1, n)
                           if labels[i] == labels[j])
        across = math.fsum(scores[i, j] for i in range(n) for j in range(i + 1, n)
                           if labels[i] != labels[j])
        explicit = (within - across) / temperature
        assert math.fsum(energies[c] for c in partition) == pytest.approx(explicit, abs=1e-12)
        explicit_values.append(explicit)
    default = ClusterTrellis.from_pairwise(scores, temperature=temperature)
    assert default.log_partition == pytest.approx(logsum(explicit_values), abs=1e-11)
    # within-minus-across = 2 * within - total: both the constant and T/2 matter.
    half_temperature = ClusterTrellis.from_pairwise(scores, temperature=temperature / 2, objective="within")
    total = math.fsum(scores[i, j] for i in range(n) for j in range(i + 1, n))
    assert default.log_partition == pytest.approx(half_temperature.log_partition - total / temperature)
    for partition in partitions((1 << n) - 1):
        assert default.log_probability(partition) == pytest.approx(half_temperature.log_probability(partition))


@pytest.mark.parametrize("scores", [np.zeros(3), np.zeros((2, 3)), [[1]], [[0, 1], [2, 0]],
                                    [[0, math.nan], [math.nan, 0]], [[0, math.inf], [math.inf, 0]]])
def test_correlation_matrix_validation(scores):
    with pytest.raises(ValueError):
        correlation_log_energies(scores)


@pytest.mark.parametrize("temperature", [0, -1, math.inf, NEG_INF, math.nan])
def test_correlation_temperature_validation(temperature):
    with pytest.raises(ValueError):
        correlation_log_energies(np.zeros((2, 2)), temperature=temperature)


def test_correlation_unknown_objective_rejected():
    with pytest.raises(ValueError):
        correlation_log_energies(np.zeros((2, 2)), objective="across")


def test_correlation_is_not_same_temperature_within_only():
    scores = np.array([[0, 2], [2, 0]])
    default = ClusterTrellis.from_pairwise(scores, temperature=2)
    within = ClusterTrellis.from_pairwise(scores, temperature=2, objective="within")
    assert default.log_probability((3,)) == pytest.approx(1 - logsum([1, -1]))
    assert within.log_probability((3,)) == pytest.approx(1 - logsum([1, 0]))
    assert default.log_probability((3,)) != pytest.approx(within.log_probability((3,)))


@pytest.mark.parametrize("atoms", [(1, 2, 4, 8), (3, 12, 48), (5, 10), (15,)])
@pytest.mark.parametrize("seed", [8, 709])
def test_complement_closed_sparse_matches_dense_and_exhaustive_oracle(atoms, seed):
    full = sum(atoms)
    n = full.bit_length()
    assert full == (1 << n) - 1
    vertices = {sum(atom for i, atom in enumerate(atoms) if subset & (1 << i))
                for subset in range(1, 1 << len(atoms))}
    rng = np.random.default_rng(seed)
    retained = {s: float(rng.normal()) for s in sorted(vertices)}
    # Retained vertices may themselves be forbidden without breaking closure.
    if len(atoms) > 1:
        retained[full] = NEG_INF
    dense_energies = np.full(1 << n, NEG_INF)
    for block, energy in retained.items():
        dense_energies[block] = energy
    dense = ClusterTrellis(dense_energies)
    sparse = ClusterTrellis.sparse(n, retained)
    assert sparse.is_sparse
    assert sparse.n_vertices == len(vertices)
    assert_distribution(sparse, dense_energies, allowed=vertices)
    assert sparse.log_partition == pytest.approx(dense.log_partition)
    np.testing.assert_allclose(sparse.pairwise_marginals(), dense.pairwise_marginals())
    for block in range(1, full + 1):
        assert sparse.log_energy(block) == dense.log_energy(block)
        assert sparse.cluster_marginal(block) == pytest.approx(dense.cluster_marginal(block))
        assert sparse.together_marginal(block) == pytest.approx(dense.together_marginal(block))
        if block in vertices:
            assert sparse.subset_log_partition(block) == pytest.approx(dense.subset_log_partition(block))
        else:
            with pytest.raises(ValueError, match="retained"):
                sparse.subset_log_partition(block)
    for p in partitions(full):
        assert sparse.log_probability(p) == pytest.approx(dense.log_probability(p))


@pytest.mark.parametrize("retained", [{7: 0, 1: 0}, {7: 0, 1: 0, 6: 0, 2: 0},
                                      {15: 0, 3: 0, 12: 0, 1: 0, 2: 0}])
def test_sparse_rejects_nonclosed_including_deeper_missing_complement(retained):
    with pytest.raises(ValueError, match="complement-closed"):
        ClusterTrellis.sparse(max(retained).bit_length(), retained)


@pytest.mark.parametrize("n,retained,error", [
    (2, {1: 0, 2: 0}, ValueError), (2, {0: 0, 3: 0}, ValueError),
    (2, {4: 0, 3: 0}, ValueError), (2, {-1: 0, 3: 0}, ValueError),
    (2, {True: 0, 3: 0}, TypeError), (2, {3.0: 0}, TypeError),
    (2, {3: math.inf}, ValueError), (2, {3: math.nan}, ValueError),
    (0, {1: 0}, ValueError),
])
def test_sparse_constructor_validation(n, retained, error):
    with pytest.raises(error):
        ClusterTrellis.sparse(n, retained)


TREE_CASES = [
    (1, {1: 0.5}, {}),
    (4, {15: 0.4, 3: -0.3, 12: 1.1, 1: 0.2, 2: -0.1, 4: 0.7, 8: -0.4},
     {15: (3, 12), 3: (1, 2), 12: (4, 8)}),
    # Three root children and a multi-item, indivisible leaf (mask 3).
    (5, {31: 0.8, 3: -0.2, 4: 0.4, 24: 0.3, 8: -0.8, 16: 0.1},
     {31: (3, 4, 24), 24: (8, 16)}),
    (4, {15: 0, 1: 0, 2: 0, 4: 0, 8: 0}, {15: (1, 2, 4, 8)}),
    # Forbidden leaf invalidates only cuts that reach it, not ancestor stops.
    (3, {7: 0.4, 3: 0.7, 4: 0.1, 1: NEG_INF, 2: 0.2}, {7: (3, 4), 3: (1, 2)}),
    (3, {7: NEG_INF, 3: 0.7, 4: 0.1, 1: 0.3, 2: 0.2}, {7: (3, 4), 3: (1, 2)}),
    # A forbidden internal stop can still be reached and split.
    (3, {7: 0.4, 3: NEG_INF, 4: 0.1, 1: 0.3, 2: 0.2}, {7: (3, 4), 3: (1, 2)}),
    (2, {3: 0.0, 1: NEG_INF, 2: NEG_INF}, {3: (1, 2)}),
]


@pytest.mark.parametrize("n,energies,children", TREE_CASES)
def test_tree_cuts_against_partition_filtered_oracle(n, energies, children):
    tree = TreeTrellis(n, energies, children)
    values, z, probs = oracle((1 << n) - 1, energies, allowed=set(energies))
    assert tree.log_partition == pytest.approx(z)
    assert_map(tree, values, z)
    expected = {node: math.fsum(p for partition, p in probs.items() if node in partition)
                for node in energies}
    actual = tree.cluster_marginals()
    assert set(actual) == set(energies)
    for node in energies:
        assert actual[node] == pytest.approx(expected[node], abs=1e-12)
    pairwise = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            pairwise[i, j] = math.fsum(p for partition, p in probs.items()
                                      if any(c & (1 << i) and c & (1 << j) for c in partition))
    np.testing.assert_allclose(tree.pairwise_marginals(), pairwise, atol=1e-12)
    np.testing.assert_allclose(np.diag(tree.pairwise_marginals()), np.ones(n), atol=1e-12)
    # Compare a dense distribution restricted to the tree nodes, not a generic
    # sparse trellis (a hierarchy need not be complement-closed).
    dense_energies = np.full(1 << n, NEG_INF)
    for node, value in energies.items():
        dense_energies[node] = value
    dense = ClusterTrellis(dense_energies)
    assert tree.log_partition == pytest.approx(dense.log_partition)


@pytest.mark.parametrize("n,energies,children", [
    (2, {1: 0, 2: 0}, {}),
    (2, {3: 0, 1: 0, 2: 0}, {3: (1,)}),
    (2, {3: 0, 1: 0, 2: 0}, {3: (1, 1, 2)}),
    (2, {3: 0, 1: 0}, {3: (1, 2)}),
    (3, {7: 0, 1: 0, 2: 0}, {7: (1, 2)}),
    (2, {3: 0, 1: 0}, {}),
    (2, {3: 0, 1: 0, 2: 0}, {1: (1, 2)}),
    (2, {3: 0, 1: 0, 2: 0}, {2: (1, 2)}),
    (0, {1: 0}, {}),
    (0, {}, {0: ()}),
    (2, {0: 0, 3: 0}, {}),
    (2, {4: 0, 3: 0}, {}),
    (2, {3: math.inf}, {}),
    (2, {3: math.nan}, {}),
])
def test_tree_constructor_validation(n, energies, children):
    with pytest.raises(ValueError):
        TreeTrellis(n, energies, children)


@pytest.mark.parametrize("energies,children", [({True: 0, 3: 0}, {}),
                                             ({3: 0}, {3.0: (1, 2)}),
                                             ({3: 0, 1: 0, 2: 0}, {3: (True, 2)})])
def test_tree_masks_must_be_integers(energies, children):
    with pytest.raises(TypeError):
        TreeTrellis(2, energies, children)


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_sampling_seed_reproducibility_and_valid_positive_support(kind):
    energies = np.array([NEG_INF, 0.2, -0.5, NEG_INF, 0.7, -0.9, 0.4, 1.0])
    model = (ClusterTrellis(energies) if kind == "dense" else
             ClusterTrellis.sparse(3, {s: energies[s] for s in range(1, 8)}))
    first = model.sample(100, seed=1208)
    assert first == model.sample(100, seed=1208)
    assert first[:20] == model.sample(20, seed=1208)
    assert len(first) == 100
    for partition in first:
        assert_valid_partition(partition, 7)
        assert all(energies[c] != NEG_INF for c in partition)
        assert math.isfinite(model.log_probability(partition))
    assert model.sample(0, seed=1208) == []


@pytest.mark.parametrize("kind", ["dense", "sparse"])
def test_samples_match_exact_distribution_with_fixed_seed_and_generous_bound(kind):
    energies = np.array([NEG_INF, 0.1, -0.2, 0.4, 0.2, -0.3, 0.5, 0.7])
    model = (ClusterTrellis(energies) if kind == "dense" else
             ClusterTrellis.sparse(3, {s: energies[s] for s in range(1, 8)}))
    _, _, expected = oracle(7, energies)
    count = 8000
    observed = Counter(canonical(p) for p in model.sample(count, seed=83519))
    assert set(observed) <= {canonical(p) for p in expected}
    assert sum(observed.values()) == count
    # More than six worst-case binomial standard errors; not a brittle p-value.
    for partition, probability in expected.items():
        assert observed[canonical(partition)] / count == pytest.approx(probability, abs=0.035)


@pytest.mark.parametrize("count,error", [(-1, ValueError), (True, TypeError), (1.5, TypeError)])
def test_sample_count_validation(count, error):
    with pytest.raises(error):
        ClusterTrellis(np.zeros(4)).sample(count, seed=1)


@pytest.mark.parametrize("case", [1, 2, 3])
@pytest.mark.parametrize("seed", [119, 207, 9003])
def test_tree_random_weights_against_independent_cut_oracle(case, seed):
    n, template, children = TREE_CASES[case]
    rng = np.random.default_rng(seed)
    energies = {node: float(rng.normal(0, 3)) for node in template}
    test_tree_cuts_against_partition_filtered_oracle(n, energies, children)


@pytest.mark.parametrize("energies", [
    {7: 1000, 3: -1000, 4: -1000, 1: -1000, 2: -1000},
    {7: -1000, 3: 1000, 4: 1000, 1: 1000, 2: 1000},
    {7: NEG_INF, 3: NEG_INF, 4: -1000, 1: -1000, 2: -1000},
])
def test_tree_extreme_energies(energies):
    test_tree_cuts_against_partition_filtered_oracle(3, energies, {7: (3, 4), 3: (1, 2)})


def test_sparse_large_dataset_does_not_require_dense_powerset():
    n = 100
    full = (1 << n) - 1
    left = (1 << 50) - 1
    right = full ^ left
    model = ClusterTrellis.sparse(n, {full: -1, left: 0.2, right: 0.3})
    z = logsum([-1, 0.5])
    assert model.n_vertices == 3
    assert model.log_partition == pytest.approx(z)
    assert model.map_clustering().log_energy == pytest.approx(0.5)
    assert model.log_probability((left, right)) == pytest.approx(0.5 - z)
    assert model.cluster_marginal(full) == pytest.approx(math.exp(-1 - z))
    assert model.together_marginal(left) == pytest.approx(1)
    assert model.together_marginal((1 << 49) | (1 << 50)) == pytest.approx(math.exp(-1 - z))
    for partition in model.sample(8, seed=213):
        assert_valid_partition(partition, full)
        assert canonical(partition) in {canonical((full,)), canonical((left, right))}


def test_exact_block_is_not_together_event():
    model = ClusterTrellis(np.zeros(8))
    # Of five partitions, {0,1} is an exact block once and stays together twice.
    assert model.cluster_marginal(3) == pytest.approx(1 / 5)
    assert model.together_marginal(3) == pytest.approx(2 / 5)
    assert model.cluster_marginal(1) == pytest.approx(2 / 5)
    assert model.together_marginal(1) == pytest.approx(1)


def test_integer_numpy_inputs_are_supported():
    assert bitmask([np.int64(0), np.int32(3)]) == 9
    model = ClusterTrellis.from_function(np.int64(2), lambda _: 0)
    assert model.log_probability((np.int64(1), np.int32(2))) == pytest.approx(-math.log(2))
    assert len(model.sample(np.int64(2), seed=5)) == 2
    assert model.cluster_marginal(np.int64(3)) == pytest.approx(0.5)
