# greenberg-clustering

A standalone Python library for exact clustering and uncertainty estimation using the cluster trellis. It independently implements the approach of Greenberg et al., *Compact Representation of Uncertainty in Clustering* (NeurIPS 2018).

## Install

From the repository root, using Python 3.11 or newer:

```bash
python -m pip install .
```

The library requires only NumPy and SciPy at runtime. You do not need Pixi, Snakemake, or the experiment data. See the [installation guide](docs/installation.md) for virtual environments and wheel installation.

## Reproduce the manuscript figures

The separate reproduction workflow regenerates the two clustering panels (1A and 1B) and the two TCGA reproduction heatmaps (Figures 2 and 3).

With Pixi installed, run from the repository root:

```bash
pixi install --locked
pixi run reproduce
pixi run verify-figures
```

The SVGs are written to `results/paper/`. The checked-in Pixi environment targets Intel macOS (`osx-64`). See the [reproduction guide](docs/reproduction.md) for individual figure commands and data provenance.

## Library quick start

Pass a symmetric affinity matrix with a zero diagonal. Positive scores favor putting a pair in the same cluster; negative scores favor separating it.

```python
from greenberg_clustering import fit_paper

scores = [[0, 2, -1], [2, 0, -1], [-1, -1, 0]]
model = fit_paper(scores)

print(model.map_clustering().clusters)  # ((0, 1), (2,))
print(model.pairwise_marginals())       # Co-clustering probabilities
```

See the [library API reference](docs/api.md) for preprocessing, MAP inference, marginal probabilities, posterior sampling, and tree-restricted inference.
