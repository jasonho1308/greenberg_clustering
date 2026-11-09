"""Illustrative hierarchy/paired-atom sparse supports, not learned by labels."""
import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from .core import ClusterTrellis, TreeTrellis, bitmask


def hierarchical_tree(scores: np.ndarray, energies: np.ndarray) -> TreeTrellis:
    """Average-linkage hierarchy over signed-score dissimilarities."""
    n = len(scores)
    if not n:
        return TreeTrellis(0, {}, {})
    masks = {i: 1 << i for i in range(n)}
    children = {}
    if n > 1:
        dissimilarities = scores.max() - scores
        np.fill_diagonal(dissimilarities, 0)
        merges = linkage(squareform(dissimilarities, checks=False), method="average")
        for k, row in enumerate(merges):
            left, right = masks[int(row[0])], masks[int(row[1])]
            masks[n + k] = left | right
            children[left | right] = (left, right)
    weights = {s: float(energies[s]) for s in masks.values()}
    return TreeTrellis(n, weights, children)


def paired_atom_sparse(n: int, energies: np.ndarray, order=None) -> ClusterTrellis:
    """Complement-closed unions of pairs in a specified order; illustrative.

    Default order is the original row order. Benchmarks should supply a seeded
    random permutation independent of labels, so group-ordered inputs do not
    accidentally supply label information through adjacent pairing.
    """
    order = tuple(range(n)) if order is None else tuple(order)
    if bitmask(order) != (1 << n) - 1 or len(order) != n:
        raise ValueError("order must be a permutation of all observation indices")
    atoms = [bitmask(order[i:i + 2]) for i in range(0, n, 2)]
    unions = [0]
    for atom in atoms:
        unions += [s | atom for s in unions]
    return ClusterTrellis.sparse(n, {s: float(energies[s]) for s in unions if s})
