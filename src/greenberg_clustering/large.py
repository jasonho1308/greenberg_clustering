"""Scalable correlation-model inference on cuts of a fixed hierarchy.

This is exact *within the supplied hierarchy*, NOT the unrestricted partition
posterior. No powerset is constructed. Building a binary linkage tree and its
2*n-1 node energies uses O(n**2) time/storage (including the input scores).
Stop/split inference is O(n); dense pairwise output takes O(n**2). SciPy's
average/complete linkage methods are supported; Euclidean-only
methods are deliberately excluded for arbitrary signed similarities.

All block energies follow the paper's within-only model:
    log E(C) = internal(C) / temperature.
Local transitions are normalized from their log-weight difference, rather than
subtracting two potentially huge partition functions. Long-double accumulation
(where wider than float64) reduces cancellation but cannot recover information
already lost to float64 rounding, or resolve arbitrarily extreme differences. Absolute
logZ/MAP values are returned as float64; unrepresentable values raise. Tiny
posterior probabilities may underflow on conversion to float64. Probability
violations beyond an explicit tolerance raise instead of being silently clipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from numbers import Integral
from time import perf_counter
from typing import Iterable, Sequence

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from .core import MAPResult, TreeTrellis, indices

__all__ = ["RestrictedTreeModel", "build_hierarchy", "fit_hierarchy", "fit_restricted"]

_LD = np.longdouble
_NEG_INF = _LD(-np.inf)
_PROBABILITY_TOLERANCE = 1e-12
_METHODS = frozenset({"complete", "average"})


def _finite_float(value, name: str) -> float:
    if not np.isfinite(value) or abs(value) > np.finfo(float).max:
        raise OverflowError(f"{name} exceeds float64 range; rescale scores/temperature")
    return float(value)


def _checked_log_probability(value):
    if np.isnan(value) or value > math.log1p(_PROBABILITY_TOLERANCE):
        raise FloatingPointError("posterior normalization violation exceeds tolerance")
    # Roundoff correction is allowed only after checking the stated tolerance.
    return min(_LD(0), value)


def _probability(value) -> float:
    return float(np.exp(_checked_log_probability(value)))


def _local_logs(stop, split):
    if stop == _NEG_INF and split == _NEG_INF:
        return _NEG_INF, _NEG_INF
    if stop == _NEG_INF:
        return _NEG_INF, _LD(0)
    if split == _NEG_INF:
        return _LD(0), _NEG_INF
    delta = split - stop
    return -np.logaddexp(_LD(0), delta), -np.logaddexp(_LD(0), -delta)


@dataclass
class RestrictedTreeModel:
    """Stable inference/sampling companion for a core :class:`TreeTrellis`.

    ``tree.energies`` and ``tree.children`` are the accessible node state; do not
    mutate them after constructing this wrapper. Custom trees may have forbidden
    (-inf) energies and indivisible multi-item leaves. Use this wrapper's
    marginal methods, not core's float64/clipping implementation, at large n.
    ``expected_clusters`` is the exact posterior expected number of blocks,
    not a count inferred by thresholding pairwise probabilities.
    """

    tree: TreeTrellis
    timings: dict[str, float] = field(default_factory=dict)
    method: str | None = None
    temperature: float | None = None
    _z: dict = field(init=False, repr=False)
    _best: dict = field(init=False, repr=False)
    _stop: dict = field(init=False, repr=False)
    _stop_log: dict = field(init=False, repr=False)
    _split_log: dict = field(init=False, repr=False)
    _order: list[int] = field(init=False, repr=False)
    _cluster_logs: dict | None = field(init=False, default=None, repr=False)

    def __post_init__(self):
        start = perf_counter()
        order, stack = [], [self.full_mask] if self.full_mask else []
        while stack:
            node = stack.pop()
            order.append(node)
            stack.extend(self.children.get(node, ()))
        self._order = order
        self._z, self._best = {0: _LD(0)}, {0: _LD(0)}
        self._stop, self._stop_log, self._split_log = {}, {}, {}
        for node in reversed(order):
            energy = _LD(self.energies[node])
            descendants = self.children.get(node, ())
            if not descendants:
                self._z[node] = self._best[node] = energy
                self._stop[node] = True
                self._stop_log[node] = _LD(0) if energy != _NEG_INF else _NEG_INF
                self._split_log[node] = _NEG_INF
                continue
            split_z = sum((self._z[c] for c in descendants), _LD(0))
            split_best = sum((self._best[c] for c in descendants), _LD(0))
            self._z[node] = np.logaddexp(energy, split_z)
            self._best[node] = max(energy, split_best)
            self._stop[node] = energy >= split_best
            self._stop_log[node], self._split_log[node] = _local_logs(energy, split_z)
            if np.isnan(self._z[node]) or self._z[node] == np.inf:
                raise OverflowError("tree log weights overflowed; rescale scores/temperature")
        if self._z[self.full_mask] != _NEG_INF:
            _finite_float(self._z[self.full_mask], "log partition")
        self.timings["inference_seconds"] = perf_counter() - start

    @property
    def n_items(self) -> int:
        return self.tree.n_items

    @property
    def full_mask(self) -> int:
        return self.tree.full_mask

    @property
    def energies(self) -> dict[int, float]:
        return self.tree.energies

    @property
    def children(self) -> dict[int, tuple[int, ...]]:
        return self.tree.children

    @property
    def support_node_count(self) -> int:
        return len(self.energies)

    @property
    def n_vertices(self) -> int:
        return self.support_node_count

    @property
    def log_partition(self) -> float:
        value = self._z[self.full_mask]
        return -math.inf if value == _NEG_INF else _finite_float(value, "log partition")

    def fit(self) -> RestrictedTreeModel:
        """Already fitted at construction; provided for core-style usage."""
        return self

    def summary(self) -> dict:
        return {"n_items": self.n_items, "support_node_count": self.support_node_count,
                "restricted_to_hierarchy": True, "method": self.method,
                "temperature": self.temperature, "timings": dict(self.timings)}

    def _normalizable(self):
        if self._z[self.full_mask] == _NEG_INF:
            raise ValueError("no positive-energy valid tree cut")

    def _mask(self, mask: int) -> int:
        if isinstance(mask, bool) or not isinstance(mask, Integral):
            raise TypeError("mask must be an integer")
        mask = int(mask)
        if not 0 < mask <= self.full_mask:
            raise ValueError("mask must be a nonempty subset of the dataset")
        return mask

    def log_energy(self, mask: int) -> float:
        return self.energies.get(self._mask(mask), -math.inf)

    def map_clustering(self) -> MAPResult:
        self._normalizable()
        stack, masks = ([self.full_mask] if self.full_mask else []), []
        while stack:
            node = stack.pop()
            if self._stop[node]:
                masks.append(node)
            else:
                stack.extend(reversed(self.children[node]))
        masks = tuple(masks)
        return MAPResult(masks, tuple(indices(s) for s in masks),
                         _finite_float(self._best[self.full_mask], "MAP log energy"),
                         self.log_probability(masks))

    def log_probability(self, partition: Iterable[int]) -> float:
        """Log probability of a covering partition; non-tree cuts have mass 0."""
        self._normalizable()
        seen, selected = 0, set()
        for mask in partition:
            mask = self._mask(mask)
            if seen & mask:
                raise ValueError("partition clusters overlap")
            seen |= mask
            selected.add(mask)
        if seen != self.full_mask:
            raise ValueError("partition must cover all items")
        if not selected.issubset(self.energies):
            return -math.inf
        stack, logp = ([self.full_mask] if self.full_mask else []), _LD(0)
        while stack:
            node = stack.pop()
            if node in selected:
                logp += self._stop_log[node]
            else:
                logp += self._split_log[node]
                stack.extend(self.children.get(node, ()))
        return float(_checked_log_probability(logp))

    def _marginal_logs(self):
        self._normalizable()
        if self._cluster_logs is None:
            reach, result = {self.full_mask: _LD(0)}, {}
            for node in self._order:
                result[node] = _checked_log_probability(reach[node] + self._stop_log[node])
                for child in self.children.get(node, ()):
                    reach[child] = reach[node] + self._split_log[node]
            self._cluster_logs = result
        return self._cluster_logs

    def cluster_log_marginal(self, mask: int) -> float:
        return float(self._marginal_logs().get(self._mask(mask), _NEG_INF))

    def cluster_marginal(self, mask: int) -> float:
        return _probability(self._marginal_logs().get(self._mask(mask), _NEG_INF))

    def cluster_marginals(self) -> dict[int, float]:
        return {s: _probability(p) for s, p in self._marginal_logs().items()}

    @property
    def expected_clusters(self) -> float:
        return math.fsum(self.cluster_marginals().values())

    def pairwise_marginals(self) -> np.ndarray:
        """Co-clustering probabilities, assigning each pair once at its LCA."""
        start = perf_counter()
        logs = self._marginal_logs()
        result = np.eye(self.n_items)
        ancestor = {self.full_mask: _NEG_INF}
        for node in self._order:
            cumulative = _checked_log_probability(np.logaddexp(ancestor[node], logs[node]))
            descendants = self.children.get(node, ())
            if not descendants:
                # Every item must belong to exactly one block along this path.
                if abs(np.expm1(cumulative)) > _PROBABILITY_TOLERANCE:
                    raise FloatingPointError("leaf block probabilities do not sum to one")
                ix = indices(node)
                result[np.ix_(ix, ix)] = 1.0
            else:
                probability = _probability(cumulative)
                groups = [indices(c) for c in descendants]
                for i, left in enumerate(groups):
                    for right in groups[i + 1:]:
                        result[np.ix_(left, right)] = probability
                        result[np.ix_(right, left)] = probability
                for child in descendants:
                    ancestor[child] = cumulative
        self.timings["pairwise_seconds"] = perf_counter() - start
        return result

    def sample(self, n_samples: int = 1, *, seed=None) -> list[tuple[int, ...]]:
        """Independent exact tree-cut samples via conditional stop/split draws."""
        if isinstance(n_samples, bool) or not isinstance(n_samples, Integral):
            raise TypeError("n_samples must be an integer")
        if n_samples < 0:
            raise ValueError("n_samples must be nonnegative")
        self._normalizable()
        rng, samples = np.random.default_rng(seed), []
        for _ in range(int(n_samples)):
            stack, partition = ([self.full_mask] if self.full_mask else []), []
            while stack:
                node = stack.pop()
                # Compare in log space; no exponentiation/renormalization of masses.
                log_draw = _LD(np.log1p(-rng.random()))
                if log_draw <= self._stop_log[node] or node not in self.children:
                    partition.append(node)
                else:
                    stack.extend(reversed(self.children[node]))
            samples.append(tuple(partition))
        return samples


def build_hierarchy(scores: Sequence[Sequence[float]], *, temperature: float = 1.0,
                    method: str = "average") -> RestrictedTreeModel:
    """Build a label-free hierarchy and fit its full-D correlation posterior.

    Distances are ``max(scores) - scores``, matching ``supports.hierarchical_tree``
    for average linkage. Energies exist ONLY for hierarchy nodes. Each unordered
    score pair is summed once across one merge, with no dense subset indexing.
    Empty inputs must have shape (0, 0); their sole cut is the empty partition.
    """
    start = perf_counter()
    matrix = np.asarray(scores, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("scores must be a square matrix")
    if not np.isfinite(matrix).all():
        raise ValueError("scores must be finite")
    if not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
        raise ValueError("scores must be symmetric")
    if np.any(np.diag(matrix) != 0):
        raise ValueError("scores must have a zero diagonal")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {sorted(_METHODS)}")
    matrix = matrix / 2 + matrix.T / 2
    n = len(matrix)
    timings = {"validation_seconds": perf_counter() - start}
    phase = perf_counter()
    if n > 1:
        with np.errstate(over="ignore", invalid="ignore"):
            distances = matrix.max() - matrix
        np.fill_diagonal(distances, 0)
        if not np.isfinite(distances).all():
            raise ValueError("linkage distances overflowed; rescale scores")
        merges = linkage(squareform(distances, checks=False), method=method)
    else:
        merges = np.empty((0, 4))
    timings["hierarchy_seconds"] = perf_counter() - phase
    phase = perf_counter()
    # Active memberships contain exactly n item IDs; one within score is kept
    # per hierarchy node, never per powerset subset.
    masks = [1 << i for i in range(n)]
    members = {i: np.array([i], dtype=np.intp) for i in range(n)}
    internal = [_LD(0) for _ in range(n)]

    children = {}
    for k, row in enumerate(merges):
        left, right = int(row[0]), int(row[1])
        a, b = members.pop(left), members.pop(right)
        cross = matrix[np.ix_(a, b)].sum(dtype=_LD)
        node = n + k
        masks.append(masks[left] | masks[right])
        children[masks[node]] = (masks[left], masks[right])
        internal.append(internal[left] + internal[right] + cross)

        members[node] = np.concatenate((a, b))
    energies = {mask: _finite_float(within / _LD(temperature),
                                    "node log energy")
                for mask, within in zip(masks, internal)}
    timings["energy_seconds"] = perf_counter() - phase
    phase = perf_counter()
    tree = TreeTrellis(n, energies, children)
    timings["core_tree_seconds"] = perf_counter() - phase
    model = RestrictedTreeModel(tree, timings, method, float(temperature))
    model.timings["total_seconds"] = perf_counter() - start
    return model


def fit_restricted(scores: Sequence[Sequence[float]], *, temperature: float = 1.0,
                   method: str = "average") -> RestrictedTreeModel:
    """Convenience entry point; see :func:`build_hierarchy` for the contract."""
    return build_hierarchy(scores, temperature=temperature, method=method)


def fit_hierarchy(scores: Sequence[Sequence[float]], *, temperature: float = 1.0,
                  method: str = "average") -> RestrictedTreeModel:
    """Stable integration API for hierarchy-restricted correlation inference."""
    return build_hierarchy(scores, temperature=temperature, method=method)
