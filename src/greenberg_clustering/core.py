"""Flat clustering uncertainty via Greenberg et al., NeurIPS 2018.

A nonempty cluster is an integer bitmask; bit i represents observation i.
All inference uses log energies. Missing/forbidden clusters have log energy -inf.
The empty set has partition function 1 (log Z = 0), not cluster energy 1.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.special import logsumexp


NEG_INF = -math.inf


def _integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _n_items(n: int) -> int:
    n = _integer(n, "n_items")
    if n < 0:
        raise ValueError("n_items must be nonnegative")
    return n


def indices(mask: int) -> tuple[int, ...]:
    """Convert a nonnegative bitmask to ascending observation indices."""
    mask = _integer(mask, "mask")
    if mask < 0:
        raise ValueError("mask must be nonnegative")
    result = []
    while mask:
        bit = mask & -mask
        result.append(bit.bit_length() - 1)
        mask ^= bit
    return tuple(result)


def bitmask(items: Iterable[int]) -> int:
    """Convert distinct, nonnegative observation indices into a bitmask."""
    result = 0
    for item in items:
        item = _integer(item, "item index")
        if item < 0:
            raise ValueError("item index must be nonnegative")
        bit = 1 << item
        if result & bit:
            raise ValueError("duplicate item index")
        result |= bit
    return result


def _log_energy(value: float) -> float:
    value = float(value)
    if math.isnan(value) or value == math.inf:
        raise ValueError("log energies must be finite or -inf")
    return value


def _add(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    hi, lo = (a, b) if a >= b else (b, a)
    return hi + math.log1p(math.exp(lo - hi))


def _matrix(scores: Sequence[Sequence[float]]) -> np.ndarray:
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[0] != scores.shape[1]:
        raise ValueError("scores must be a square matrix")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if not np.allclose(scores, scores.T, rtol=1e-12, atol=1e-12):
        raise ValueError("scores must be symmetric")
    if not np.allclose(np.diag(scores), 0, rtol=0, atol=1e-12):
        raise ValueError("scores must have a zero diagonal")
    return (scores + scores.T) / 2


def correlation_log_energies(
    scores: Sequence[Sequence[float]], *, temperature: float = 1.0,
    max_items: int = 18,
) -> np.ndarray:
    """Build subset log energies using Appendix B.1 Fact 7 / Algorithm 3.

    After reading the n*n matrix, use O(2**n) scalar arithmetic and storage:
    log E(C) = log E(C minus i) + log E(C minus j)
               - log E(C minus both i,j) + w_ij.

    The sole pairwise model is log E(C) = sum of within-cluster scores / T, as
    defined in the official 2018 supplementary Appendix B/B.1 (pp.12-13).
    Singleton log energy is zero. No across-score subtraction is implied.


    """
    matrix = _matrix(scores)
    n = len(matrix)
    if n > _n_items(max_items):
        raise ValueError("full subset energies exceed max_items safety limit")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    internal = np.zeros(1 << n)
    for mask in range(1, 1 << n):
        bit = mask & -mask
        i = bit.bit_length() - 1
        rest = mask ^ bit
        if rest:
            second = rest & -rest
            j = second.bit_length() - 1
            # Logarithmic form of the paper's four-energy memoized identity.
            internal[mask] = (internal[rest] + internal[mask ^ second]
                              - internal[rest ^ second] + matrix[i, j])
    result = internal / temperature
    result[0] = NEG_INF
    if not np.isfinite(result[1:]).all():
        raise ValueError("scores/temperature overflowed log energies")
    return result


@dataclass(frozen=True)
class MAPResult:
    """A MAP partition in both bitmask and human-readable index form."""
    masks: tuple[int, ...]
    clusters: tuple[tuple[int, ...], ...]
    log_energy: float
    log_probability: float


class ClusterTrellis:
    """Exact anchored-subset DP (paper Algorithms 1/2 and section 3.3).

    Full trellis: O(3**n) inference time, O(2**n) persistent storage. No list
    of Bell(n) partitions or trellis edges is materialized. Sparse mode accepts
    only a recursively complement-closed vertex family (paper section 4.1).
    """

    def __init__(self, log_energies: Sequence[float], *, max_items: int = 18):
        values = np.asarray(log_energies, dtype=float)
        if values.ndim != 1 or len(values) == 0 or len(values) & (len(values) - 1):
            raise ValueError("log_energies must have length 2**n_items")
        n = len(values).bit_length() - 1
        if n > _n_items(max_items):
            raise ValueError("full trellis exceeds max_items safety limit")
        self.n_items = n
        self.full_mask = len(values) - 1
        self._energies = np.array([_log_energy(x) for x in values], dtype=float)
        self._energies[0] = NEG_INF
        self._vertices = None
        self._ordered_vertices = None
        self._log_z: dict[int, float] = {0: 0.0}
        self._best: dict[int, float] = {0: 0.0}
        self._choice: dict[int, int] = {}
        self._fitted = False
        self._together = None

    @classmethod
    def from_function(cls, n_items: int, log_energy: Callable[[int], float],
                      *, max_items: int = 18) -> ClusterTrellis:
        n_items = _n_items(n_items)
        if n_items > _n_items(max_items):
            raise ValueError("full trellis exceeds max_items safety limit")
        return cls([NEG_INF] + [log_energy(s) for s in range(1, 1 << n_items)],
                   max_items=max_items)

    @classmethod
    def from_pairwise(cls, scores: Sequence[Sequence[float]], **kwargs) -> ClusterTrellis:
        max_items = kwargs.get("max_items", 18)
        return cls(correlation_log_energies(scores, **kwargs), max_items=max_items)

    @classmethod
    def sparse(cls, n_items: int, log_energies: Mapping[int, float]) -> ClusterTrellis:
        """Exact distribution on a complement-closed sparse support.

        Every retained nonempty vertex needs an explicit log energy; all omitted
        clusters have energy zero. The full dataset must be retained. Validate
        A proper-subset B implies B\\A is retained. Validation is O(|V|**2).
        No full powerset is allocated. Nonclosed families are rejected rather
        than silently applying the paper's sparse guarantee outside its scope.
        """
        n_items = _n_items(n_items)
        full = (1 << n_items) - 1
        energies = {}
        for mask, value in log_energies.items():
            mask = _integer(mask, "cluster mask")
            if mask <= 0 or mask > full:
                raise ValueError("sparse masks must be nonempty subsets of the dataset")
            energies[mask] = _log_energy(value)
        if full and full not in energies:
            raise ValueError("sparse trellis must retain the full dataset")
        vertices = set(energies)
        for a in vertices:
            for b in vertices:
                if a != b and a & b == a and (b ^ a) not in vertices:
                    raise ValueError(f"not complement-closed: missing mask {b ^ a}")
        result = cls.__new__(cls)
        result.n_items, result.full_mask = n_items, full
        result._energies, result._vertices = energies, vertices
        result._ordered_vertices = tuple(sorted(vertices))
        result._log_z, result._best, result._choice = {0: 0.0}, {0: 0.0}, {}
        result._fitted, result._together = False, None
        return result

    @property
    def is_sparse(self) -> bool:
        return self._vertices is not None

    @property
    def n_vertices(self) -> int:
        return len(self._vertices) if self.is_sparse else self.full_mask

    def _mask(self, mask: int, *, nonempty: bool = False) -> int:
        mask = _integer(mask, "mask")
        if mask < int(nonempty) or mask > self.full_mask:
            raise ValueError("mask is not a valid subset of the dataset")
        return mask

    def log_energy(self, mask: int) -> float:
        mask = self._mask(mask)
        if self.is_sparse:
            return self._energies.get(mask, NEG_INF)
        return float(self._energies[mask])

    def _candidates(self, state: int):
        anchor = state & -state
        if self.is_sparse:
            # Increasing order also makes exact MAP ties deterministic.
            yield from (c for c in self._ordered_vertices
                        if c & anchor and c & state == c)
        else:
            rest = state ^ anchor
            sub = rest
            while True:
                yield sub | anchor
                if sub == 0:
                    break
                sub = (sub - 1) & rest

    def fit(self) -> ClusterTrellis:
        """Compute all available subtrellis Z/MAP values bottom-up."""
        if self._fitted:
            return self
        states = self._ordered_vertices if self.is_sparse else range(1, self.full_mask + 1)
        for state in states:
            total, best, choice = NEG_INF, NEG_INF, 0
            for cluster in self._candidates(state):
                rest = state ^ cluster
                energy = self.log_energy(cluster)
                term = energy + self._log_z[rest]
                value = energy + self._best[rest]
                total = _add(total, term)
                if value > best or (value == best and (choice == 0 or cluster < choice)):
                    best, choice = value, cluster
            if total == math.inf or best == math.inf or math.isnan(total) or math.isnan(best):
                raise OverflowError("partition log weight exceeds floating-point range; rescale energies")
            self._log_z[state], self._best[state] = total, best
            self._choice[state] = choice
        self._fitted = True
        return self

    @property
    def log_partition(self) -> float:
        return self.fit()._log_z[self.full_mask]

    def _normalizable(self):
        if self.log_partition == NEG_INF:
            raise ValueError("no positive-energy valid partition: distribution is undefined")

    def subset_log_partition(self, mask: int) -> float:
        mask = self._mask(mask)
        self.fit()
        if mask not in self._log_z:
            raise ValueError("subset is not a retained sparse trellis vertex")
        return self._log_z[mask]

    def map_clustering(self) -> MAPResult:
        self._normalizable()
        state, clusters = self.full_mask, []
        while state:
            cluster = self._choice[state]
            clusters.append(cluster)
            state ^= cluster
        masks = tuple(clusters)
        value = self._best[self.full_mask]
        return MAPResult(masks, tuple(indices(c) for c in masks), value,
                         value - self.log_partition)

    def log_probability(self, partition: Iterable[int]) -> float:
        """Probability of an unordered partition, supplied as disjoint masks."""
        self._normalizable()
        seen, value = 0, 0.0
        for cluster in partition:
            cluster = self._mask(cluster, nonempty=True)
            if seen & cluster:
                raise ValueError("partition clusters overlap")
            seen |= cluster
            value += self.log_energy(cluster)
        if seen != self.full_mask:
            raise ValueError("partition must cover all items")
        return value - self.log_partition

    def cluster_log_marginal(self, mask: int) -> float:
        """log P(C appears as an exact block), not P(C merely stays together)."""
        mask = self._mask(mask, nonempty=True)
        self._normalizable()
        energy = self.log_energy(mask)
        if energy == NEG_INF:
            return NEG_INF
        return min(0.0, energy + self._log_z[self.full_mask ^ mask] - self.log_partition)

    def cluster_marginal(self, mask: int) -> float:
        return math.exp(self.cluster_log_marginal(mask))

    def cluster_marginals(self) -> dict[int, float]:
        """All retained block marginals; omitted sparse blocks have marginal 0."""
        masks = self._ordered_vertices if self.is_sparse else range(1, self.full_mask + 1)
        return {s: self.cluster_marginal(s) for s in masks}

    def together_marginal(self, mask: int) -> float:
        """P(all elements in nonempty mask lie in the same block), section 3.3."""
        mask = self._mask(mask, nonempty=True)
        self._normalizable()
        if self.is_sparse:
            values = [self.cluster_log_marginal(s) for s in self._vertices if s & mask == mask]
            return min(1.0, math.exp(float(logsumexp(values)))) if values else 0.0
        if self._together is None:
            values = np.zeros(self.full_mask + 1)
            for s in range(1, self.full_mask + 1):
                values[s] = self.cluster_marginal(s)
            # Superset zeta transform: all same-block queries in O(n 2**n).
            for i in range(self.n_items):
                step = 1 << i
                view = values.reshape(-1, 2 * step)
                view[:, :step] += view[:, step:]
            self._together = np.clip(values, 0, 1)
        return float(self._together[mask])

    def together_log_marginal(self, mask: int) -> float:
        """Stable log P(a nonempty group belongs to one block).

        Sum exact-block LOG marginals, not logarithms of ordinary probabilities.
        This preserves paper-scale values below exp(-745), where floats underflow.
        """
        mask = self._mask(mask, nonempty=True)
        self._normalizable()
        vertices = self._ordered_vertices if self.is_sparse else range(1, self.full_mask + 1)
        assert vertices is not None
        terms = [self.cluster_log_marginal(s) for s in vertices if s & mask == mask]
        return min(0.0, float(logsumexp(terms))) if terms else NEG_INF

    def pairwise_log_marginals(self) -> np.ndarray:
        """Exact same-cluster log probabilities; diagonal is log(1)=0."""
        self._normalizable()
        result = np.zeros((self.n_items, self.n_items))
        for i in range(self.n_items):
            for j in range(i + 1, self.n_items):
                result[i, j] = result[j, i] = self.together_log_marginal((1 << i) | (1 << j))
        return result

    def pairwise_marginals(self) -> np.ndarray:
        result = np.eye(self.n_items)
        for i in range(self.n_items):
            for j in range(i + 1, self.n_items):
                result[i, j] = result[j, i] = self.together_marginal((1 << i) | (1 << j))
        self._normalizable()
        return result

    def sample(self, n_samples: int = 1, *, seed: int | None = None) -> list[tuple[int, ...]]:
        """Exact posterior samples using conditional DP transitions (extension)."""
        n_samples = _integer(n_samples, "n_samples")
        if n_samples < 0:
            raise ValueError("n_samples must be nonnegative")
        self._normalizable()
        rng, result = np.random.default_rng(seed), []
        for _ in range(n_samples):
            state, partition = self.full_mask, []
            while state:
                candidates = list(self._candidates(state))
                logs = np.array([self.log_energy(c) + self._log_z[state ^ c] for c in candidates])
                probs = np.exp(logs - logsumexp(logs))
                cluster = candidates[int(rng.choice(len(candidates), p=probs / probs.sum()))]
                partition.append(cluster)
                state ^= cluster
            result.append(tuple(partition))
        return result


class TreeTrellis:
    """Linear-time stop-or-split inference over cuts of a fixed hierarchy.

    Trees are not generally recursively complement-closed. Use this specialized
    algorithm rather than the generic sparse recurrence. children maps each
    internal mask to disjoint child masks whose union is the parent. Leaves
    may be multi-item, indivisible blocks. Marginals use top-down reach weights.
    """

    def __init__(self, n_items: int, log_energies: Mapping[int, float],
                 children: Mapping[int, Sequence[int]]):
        self.n_items = _n_items(n_items)
        self.full_mask = (1 << self.n_items) - 1
        self.energies = {}
        for s, e in log_energies.items():
            s = _integer(s, "node mask")
            if s <= 0 or s > self.full_mask:
                raise ValueError("tree nodes must be nonempty dataset subsets")
            self.energies[s] = _log_energy(e)
        self.children = {}
        for parent, descendants in children.items():
            parent = _integer(parent, "parent mask")
            descendants = tuple(_integer(c, "child mask") for c in descendants)
            if parent not in self.energies or len(descendants) < 2:
                raise ValueError("internal nodes need energy and at least two children")
            union = 0
            for child in descendants:
                if child not in self.energies or child == parent or union & child:
                    raise ValueError("children must be retained, disjoint, strict subsets")
                union |= child
            if union != parent:
                raise ValueError("children must cover their parent")
            self.children[parent] = descendants
        if not self.full_mask:
            if self.energies or self.children:
                raise ValueError("empty dataset must have an empty tree")
            self._order = []
        else:
            if self.full_mask not in self.energies:
                raise ValueError("tree must retain its full-dataset root")
            seen, order = set(), []
            stack = [self.full_mask]
            while stack:
                node = stack.pop()
                if node in seen:
                    raise ValueError("a tree node must have exactly one parent")
                seen.add(node)
                order.append(node)
                stack.extend(self.children.get(node, ()))
            if seen != set(self.energies):
                raise ValueError("tree contains disconnected nodes")
            self._order = order[::-1]
        self._z, self._best, self._stop = {0: 0.0}, {0: 0.0}, {}
        for node in self._order:
            energy = self.energies[node]
            if node not in self.children:
                self._z[node], self._best[node], self._stop[node] = energy, energy, True
            else:
                split_z = sum(self._z[c] for c in self.children[node])
                split_best = sum(self._best[c] for c in self.children[node])
                self._z[node] = _add(energy, split_z)
                self._best[node] = max(energy, split_best)
                self._stop[node] = energy >= split_best
            if self._z[node] == math.inf or math.isnan(self._z[node]):
                raise OverflowError("tree log weight exceeds floating-point range; rescale energies")

    @property
    def log_partition(self) -> float:
        return self._z[self.full_mask]

    def _normalizable(self):
        if self.log_partition == NEG_INF:
            raise ValueError("no positive-energy valid tree cut")

    def map_clustering(self) -> MAPResult:
        self._normalizable()
        stack = [self.full_mask] if self.full_mask else []
        masks = []
        while stack:
            node = stack.pop()
            if self._stop[node]:
                masks.append(node)
            else:
                stack.extend(reversed(self.children[node]))
        value = self._best[self.full_mask]
        masks = tuple(masks)
        return MAPResult(masks, tuple(indices(s) for s in masks), value, value - self.log_partition)

    def cluster_marginals(self) -> dict[int, float]:
        self._normalizable()
        if not self.full_mask:
            return {}
        reach, result = {self.full_mask: 0.0}, {}
        for node in reversed(self._order):
            log_reach = reach[node]
            if log_reach == NEG_INF or self._z[node] == NEG_INF:
                result[node] = 0.0
                for child in self.children.get(node, ()):
                    reach[child] = NEG_INF
                continue
            result[node] = min(1.0, math.exp(log_reach + self.energies[node] - self._z[node]))
            if node in self.children:
                split = sum(self._z[c] for c in self.children[node])
                for child in self.children[node]:
                    reach[child] = log_reach + split - self._z[node]
        return result

    def pairwise_marginals(self) -> np.ndarray:
        result = np.zeros((self.n_items, self.n_items))
        for node, probability in self.cluster_marginals().items():
            ix = indices(node)
            result[np.ix_(ix, ix)] += probability
        return np.clip(result, 0, 1)
