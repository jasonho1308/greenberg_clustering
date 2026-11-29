# Library API

## Choose an inference method

| Goal | Entry point | What is included |
| --- | --- | --- |
| Exact inference on a small dataset | `greenberg_clustering.fit_paper` | All partitions of the observations |
| Exact inference within one hierarchy | `greenberg_clustering.large.fit_hierarchy` | Partitions formed by cutting that hierarchy; not the unrestricted posterior |
| Approximate sampling by perturbing pairwise scores | `greenberg_clustering.perturb_and_map` | MAP partitions from perturbed scores; not exact posterior draws |

## Fit from an affinity matrix

`fit_paper(scores, temperature=1, max_items=18)` returns a fitted `ClusterTrellis`. Pass a nonempty `n × n` array of finite, symmetric affinities with a zero diagonal, not a distance matrix. Row and column `i` refer to the same observation. The log weight of a partition is the sum of its unordered within-cluster affinities divided by `temperature`, which must be positive. For a fixed support, changing the temperature changes the probabilities but not the mathematical MAP objective's ordering.

```python
from greenberg_clustering import bitmask, fit_paper, indices
from greenberg_clustering.partition_utils import partition_labels

scores = [[0, 2, -1], [2, 0, -1], [-1, -1, 0]]
model = fit_paper(scores)
result = model.map_clustering()

print(result.clusters)                  # ((0, 1), (2,))
print(result.masks)                     # (3, 4)
print(partition_labels(result.masks, 3))  # [0 0 1]

pair = bitmask([0, 1])                   # 3 (binary 011)
assert indices(pair) == (0, 1)
assert model.cluster_marginal(pair) < model.together_marginal(pair)
```

A mask encodes a set of zero-based item indices; bit `i` is set when item `i` is present. A partition supplied as masks must use disjoint, nonempty blocks that cover every item. For example, `(3, 4)` encodes `{{0, 1}, {2}}`.

### Read the fit and its uncertainty

| Attribute or method | Returns |
| --- | --- |
| `model.log_partition` | Log of the sum of unnormalized weights across all allowed partitions. |
| `model.map_clustering()` | `MAPResult` with `clusters` (index tuples), `masks`, `log_energy` (unnormalized log weight), and `log_probability`. |
| `model.log_probability(partition)` | Log posterior probability of the specified partition, supplied as masks. |
| `model.cluster_marginal(mask)` / `model.cluster_log_marginal(mask)` | Probability or log probability that the mask occurs as an **exact block**, with no additional items. |
| `model.cluster_marginals()` | A dictionary of exact-block probabilities keyed by retained masks. |
| `model.together_marginal(mask)` / `model.together_log_marginal(mask)` | Probability or log probability that all items in the mask share a block, which may include more items. |
| `model.pairwise_marginals()` / `model.pairwise_log_marginals()` | An `n × n` matrix for pairwise co-clustering. The diagonal is `1` for probabilities and `0` for log probabilities. |
| `model.sample(n_samples=1, *, seed=None)` | Exact posterior draws on the model's support, as a list of tuples of cluster masks. Set `seed` for repeatable draws. |

Use the log-space methods for very small probabilities. Unrestricted inference uses `O(3^n)` time and `O(2^n)` persistent storage for its partition-function and MAP dynamic program. The default `max_items=18` is a guard, not a guarantee that fitting or computing marginals will be fast.

## Start from nonnegative features

`preprocess_expression(expression, top_genes=3000, epsilon=1e-8, *, log_base="e")` accepts a finite, nonnegative matrix with rows for observations and columns for features. It selects up to `top_genes` features by raw population variance, applies `log_base(x + epsilon)`, and sets off-diagonal affinities to the mean pairwise Euclidean distance minus each pair's distance. The output has fields `scores`, `log_expression`, `selected_indices` (original column indices), and `metadata` (preprocessing settings).

```python
from greenberg_clustering import fit_paper, preprocess_expression

expression = [[5, 1, 4], [6, 1, 3], [1, 5, 1]]
prepared = preprocess_expression(expression, top_genes=2, epsilon=1e-16, log_base=2)
model = fit_paper(prepared.scores)
print(model.map_clustering().clusters)
```

The historical TCGA reproduction explicitly uses `log_base=2` and `epsilon=1e-16`, not the defaults. If your inputs have already been transformed or include negative values, construct your own affinities rather than passing them through this preprocessing function.

## Restrict inference to a hierarchy

`fit_hierarchy(scores, *, temperature=1.0, method="average")` returns a `RestrictedTreeModel`. Use `method="average"` or `method="complete"`. It builds a hierarchy using `max(scores) - scores` as off-diagonal dissimilarities, then normalizes the model over partitions whose blocks form a cut of that tree. These cuts need not correspond to one horizontal dendrogram threshold.

```python
from greenberg_clustering.large import fit_hierarchy

scores = [[0, 2, -1], [2, 0, -1], [-1, -1, 0]]
restricted = fit_hierarchy(scores, method="average")
print(restricted.map_clustering().clusters)
print(restricted.expected_clusters)  # Posterior mean number of blocks
```

The restricted model provides `log_partition`, `map_clustering()`, `log_probability(...)`, exact-block marginals, `pairwise_marginals()`, and `sample(...)`. All refer to the restricted posterior. The inference avoids building the full subset trellis; the input affinity matrix and an optional full pairwise probability matrix still scale quadratically with the number of observations.

## Perturb-and-MAP

`perturb_and_map(scores, n_samples=100, seed=2018, temperature=1)` adds independent Gumbel noise to each unordered pair score after temperature scaling and solves MAP for each draw. It returns mask partitions and supports between 1 and 12 items. Use `partition_utils.empirical_pairs(partitions, n)` to summarize draws as co-clustering frequencies. For **exact** posterior draws, use a fitted model's `sample()` instead.

## Advanced constructors and utilities

| API | Use |
| --- | --- |
| `correlation_log_energies(scores, *, temperature=1.0, max_items=18)` | Build the pairwise-model log energies in a NumPy array indexed by subset mask. |
| `ClusterTrellis.from_pairwise(scores, **kwargs)` | Construct a `ClusterTrellis` from scores. `fit_paper` is the convenience entry point for fitting it. |
| `ClusterTrellis.from_function(n_items, log_energy, *, max_items=18)` | Supply a custom log-energy function on nonempty masks; use `-inf` to forbid a block. |
| `ClusterTrellis.sparse(n_items, log_energies)` | Fit on a supplied complement-closed family of masks. The full set must be retained; if both `A` and its proper superset `B` are retained, `B \ A` must also be retained. Omitted blocks have zero probability. |
| `TreeTrellis(n_items, log_energies, children)` | Supply a custom fixed hierarchy. Each parent's child masks must be disjoint and cover the parent. |
| `partition_utils.labels_partition(labels)` / `partition_utils.partition_labels(partition, n)` | Convert observation labels to mask partitions and back. The partition records grouping, not the original label names. |

See the [method audit](paper-method.md) for the model equations, source references, and reproduction assumptions. Model probabilities describe uncertainty under the fitted clustering model, not calibrated clinical probabilities.
