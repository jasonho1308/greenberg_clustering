"""Declared reproduction profile for the published W/figure convention.

Within-only block log energies are confirmed by the official supplementary
Appendix B/B.1. The original historical expression files have been recovered;
explicit log_base=2 and epsilon=1e-16 reproduce the published scores. Those
preprocessing parameters are empirically recovered, not author-code provenance.
Natural-log defaults are retained for backwards compatibility with other runs.
Only NumPy/SciPy and the production core are imported. Perturb-and-MAP is a
pairwise-noise heuristic, not an exact posterior sampler.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Integral, Real
from typing import cast

import numpy as np
from scipy.spatial.distance import pdist, squareform

from .core import ClusterTrellis


@dataclass(frozen=True)
class PreprocessedExpression:
    """Selected log-expression features, pairwise scores, and declared choices."""

    scores: np.ndarray
    log_expression: np.ndarray
    selected_indices: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class PerturbAndMAPDetails:
    """Audit data; noises follow row-major upper-triangle (i<j) order."""

    samples: list[tuple[int, ...]]
    noises: np.ndarray
    perturbed_map_log_energies: np.ndarray
    metadata: dict


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive_scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be finite and positive")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _scores_matrix(scores):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[0] != scores.shape[1]:
        raise ValueError("scores must be a nonempty square matrix")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if not np.allclose(scores, scores.T, rtol=1e-12, atol=1e-12):
        raise ValueError("scores must be symmetric")
    if not np.allclose(np.diag(scores), 0, rtol=0, atol=1e-12):
        raise ValueError("scores must have a zero diagonal")
    scores = scores / 2 + scores.T / 2
    np.fill_diagonal(scores, 0)
    return scores


def preprocess_expression(expression, top_genes=3000, epsilon=1e-8, *, log_base="e") -> PreprocessedExpression:
    """Select raw population-variance features, then explicitly log(x+epsilon).

    Input is samples x features, finite, nonnegative and nonempty in both axes.
    Descending raw variance (ddof=0) selects min(top_genes,p) columns; exact ties
    retain original column order. Off-diagonal scores are -d + mean(d), where d
    is Euclidean distance on selected log features. The diagonal is zero. There
    is no exp(-d), median bandwidth, SD scaling, or other score normalization.
    A single observation has no pairs and receives a 1x1 zero score matrix.
    Defaults retain the previous natural-log profile; the recovered original
    experiment requires log_base=2 and epsilon=1e-16 explicitly.
    """
    top_genes = _positive_integer(top_genes, "top_genes")
    epsilon = _positive_scalar(epsilon, "epsilon")
    if isinstance(log_base, str) and log_base == "e":
        base = "e"
    else:
        base = _positive_scalar(log_base, "log_base")
        if base == 1:
            raise ValueError("log_base must not be one")
    expression = np.asarray(expression, dtype=float)
    if expression.ndim != 2 or 0 in expression.shape:
        raise ValueError("expression must be a nonempty samples x features matrix")
    if not np.isfinite(expression).all() or np.any(expression < 0):
        raise ValueError("expression must be finite and nonnegative")
    with np.errstate(over="ignore", invalid="ignore"):
        variances = np.var(expression, axis=0, ddof=0)
    if not np.isfinite(variances).all():
        raise ValueError("raw feature variance overflowed floating-point range")
    selected = np.argsort(-variances, kind="stable")[:min(top_genes, expression.shape[1])]
    with np.errstate(over="ignore", invalid="ignore"):
        values = expression[:, selected] + epsilon
        if base == "e":
            log_expression = np.log(values)
        elif base == 2:
            log_expression = np.log2(values)
        else:
            log_expression = np.log(values) / np.log(base)
    if not np.isfinite(log_expression).all():
        raise ValueError("expression + epsilon overflowed floating-point range")
    distances = pdist(log_expression, metric="euclidean")
    if not np.isfinite(distances).all():
        raise ValueError("log-expression distances overflowed floating-point range")
    # Dividing before summation avoids overflow in the mean of finite distances.
    center = float(np.sum(distances / len(distances))) if len(distances) else 0.0
    scores = squareform(center - distances) if len(expression) > 1 else np.zeros((1, 1))
    metadata = {
        "profile": "published-figure-within",
        "n_items": int(expression.shape[0]),
        "n_input_features": int(expression.shape[1]),
        "n_selected_features": int(len(selected)),
        "top_genes": top_genes,
        "epsilon": epsilon,
        "log_base": base,
        "log_transform": "ln(x + epsilon)" if base == "e" else f"log_{base:g}(x + epsilon)",
        "feature_selection": "descending raw variance; stable original-column ties",
        "variance_ddof": 0,
        "distance": "Euclidean on selected natural-log expression" if base == "e" else f"Euclidean on selected base-{base:g} log expression",
        "distance_mean": center,
        "scores": "-distance + mean(unique off-diagonal distances); diagonal zero",
        "additional_scaling": "none",
        "objective": "within",
        "interpretation": "Appendix B confirms within-only energies; log2 with epsilon=1e-16 empirically reproduces the recovered original data, not author-code provenance",
    }
    return PreprocessedExpression(scores, log_expression, selected, metadata)


def fit_paper(scores, temperature=1, max_items=18) -> ClusterTrellis:
    """Fit the published-figure profile: log weight = sum(within W)/T."""
    scores = _scores_matrix(scores)
    temperature = _positive_scalar(temperature, "temperature")
    max_items = _positive_integer(max_items, "max_items")
    return ClusterTrellis.from_pairwise(
        scores, temperature=temperature, max_items=max_items
    ).fit()


class _WithinSubsetMAP:
    """Anchored cardinality DP; O(3**n) transition memory, limited to n<=12.

    Ascending candidates give the same smallest-mask tie rule as the core.
    Only input-independent topology/membership is cached; draw-specific energies
    and choices are local, so independent callers never share mutable DP state.
    """

    def __init__(self, n_items):
        if not 1 <= n_items <= 12:
            raise ValueError("perturb-and-MAP accelerator requires 1 <= n_items <= 12")
        self.full_mask = (1 << n_items) - 1
        self.upper = np.triu_indices(n_items, 1)
        self.batches = []
        masks = np.arange(self.full_mask + 1, dtype=np.int32)
        for k in range(1, n_items + 1):
            states = np.array([int(s) for s in masks[1:] if int(s).bit_count() == k], dtype=np.int32)
            candidates = np.empty((len(states), 1 << (k - 1)), dtype=np.int32)
            for row, state in enumerate(states):
                state = int(state)
                anchor = state & -state
                tail = state ^ anchor
                sub, descending = tail, []
                while True:
                    descending.append(sub | anchor)
                    if sub == 0:
                        break
                    sub = (sub - 1) & tail
                candidates[row] = descending[::-1]
            self.batches.append((states, candidates, states[:, None] ^ candidates))
        membership = ((masks[:, None] >> np.arange(n_items)) & 1).astype(float)
        self.pair_membership = membership[:, self.upper[0]] * membership[:, self.upper[1]]

    def solve(self, upper_scores):
        with np.errstate(over="ignore", invalid="ignore"):
            energies = self.pair_membership @ upper_scores
        if not np.isfinite(energies).all():
            raise ValueError("perturbed within energies overflowed floating-point range")
        best = np.full(self.full_mask + 1, -np.inf)
        best[0] = 0
        choice = np.zeros(self.full_mask + 1, dtype=np.int32)
        for states, candidates, remainders in self.batches:
            with np.errstate(over="ignore", invalid="ignore"):
                values = energies[candidates] + best[remainders]
            arg = values.argmax(axis=1)
            best[states] = values[np.arange(len(states)), arg]
            choice[states] = candidates[np.arange(len(states)), arg]
        if not np.isfinite(best[self.full_mask]):
            raise ValueError("perturbed partition energy overflowed floating-point range")
        state, partition = self.full_mask, []
        while state:
            cluster = int(choice[state])
            partition.append(cluster)
            state ^= cluster
        return tuple(partition), float(best[self.full_mask])


@lru_cache(maxsize=12)
def _map_engine(n_items):
    return _WithinSubsetMAP(n_items)


def _perturb(scores, n_samples, seed, temperature, details):
    scores = _scores_matrix(scores)
    n_samples = _positive_integer(n_samples, "n_samples")
    temperature = _positive_scalar(temperature, "temperature")
    if len(scores) > 12:
        raise ValueError("perturb-and-MAP requires n_items <= 12 (transition-memory safety limit)")
    if isinstance(seed, (bool, np.bool_)) or (seed is not None and (
            not isinstance(seed, Integral) or seed < 0)):
        raise ValueError("seed must be a nonnegative integer or None")
    engine = _map_engine(len(scores))
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = scores[engine.upper] / temperature
    if not np.isfinite(normalized).all():
        raise ValueError("scores/temperature overflowed floating-point range")
    rng = np.random.default_rng(seed)
    samples, values = [], []
    noises = np.empty((n_samples, len(normalized))) if details else None
    for i in range(n_samples):
        noise = rng.gumbel(loc=0.0, scale=1.0, size=len(normalized))
        with np.errstate(over="ignore", invalid="ignore"):
            perturbed = normalized + noise
        if not np.isfinite(perturbed).all():
            raise ValueError("perturbed scores overflowed floating-point range")
        partition, value = engine.solve(perturbed)
        samples.append(partition)
        if details:
            assert noises is not None
            noises[i] = noise
            values.append(value)
    if not details:
        return samples
    assert noises is not None
    return PerturbAndMAPDetails(samples, noises, np.asarray(values), {
        "profile": "published-figure-within",
        "objective": "within",
        "temperature": temperature,
        "seed": None if seed is None else int(seed),
        "n_samples": n_samples,
        "rng": "numpy.random.default_rng (PCG64)",
        "noise": "independent Gumbel(location=0, scale=1); no mean subtraction",
        "edge_order": "row-major upper triangle i<j; reflected symmetrically; diagonal zero",
        "perturbation": "scores/temperature + noise; within-only MAP at T=1",
        "exact_posterior_samples": False,
        "probability_smoothing": "none; downstream empirical zeros must be retained",
    })


def perturb_and_map(scores, n_samples=100, seed=2018, temperature=1) -> list[tuple[int, ...]]:
    """Pairwise Gumbel(0,1) perturbations of scores/T followed by within MAP.

    Draw one independent, uncentered noise per upper-triangle pair per sample
    using NumPy default_rng(seed), in row-major order. Reflect each draw to the
    lower triangle, keep diagonal zero, and solve at temperature one. No Euler
    constant or empirical mean is subtracted. Requires 1<=n<=12 and a positive
    sample count; returns anchored bitmask partitions, not posterior probabilities.
    No downstream smoothing or replacement of empirical zeros is justified here.
    """
    return cast(list[tuple[int, ...]], _perturb(scores, n_samples, seed, temperature, details=False))


def perturb_and_map_details(scores, n_samples=100, seed=2018, temperature=1) -> PerturbAndMAPDetails:
    """Same draws/results as perturb_and_map, plus exact noise and MAP audits."""
    return cast(PerturbAndMAPDetails, _perturb(scores, n_samples, seed, temperature, details=True))
