"""Reusable subset-MAP acceleration and partition/marginal utilities.

No cohort, project path, plotting, or workflow dependency is required.
The accelerator uses O(3**n) transition memory and is guarded at n<=12.
"""
from __future__ import annotations

import numpy as np
from .core import indices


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
        """Block log energy = sum of within-cluster unordered pair scores / T."""
        scores = np.asarray(scores, dtype=float)
        if scores.shape != (self.n_items, self.n_items) or not np.isfinite(scores).all():
            raise ValueError("scores have wrong shape or nonfinite entries")
        if not np.allclose(scores, scores.T, rtol=1e-12, atol=1e-12) or not np.allclose(np.diag(scores), 0, atol=1e-12):
            raise ValueError("scores must be symmetric with zero diagonal")
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        scores = (scores + scores.T) / 2
        values = (self.pair_membership @ scores[self.upper]) / temperature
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
