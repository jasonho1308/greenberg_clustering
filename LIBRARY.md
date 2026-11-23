# greenberg-clustering: standalone numerical library

Independent Python reimplementation of Greenberg et al., *Compact Representation
of Uncertainty in Clustering* (NeurIPS 2018). Not the authors' official software.

## Use in any Python project

Install the built `greenberg_clustering-0.3.0-py3-none-any.whl` with that project's
dependency manager. Its only required dependencies are **NumPy and SciPy**.
The wheel does not include or require the reproduction project, BRCA/B-ALL data,
plotting code, Snakemake, pandas, scikit-learn, or any repository-relative paths.

```python
import numpy as np
from greenberg_clustering import ClusterTrellis, fit_paper
from greenberg_clustering.large import fit_hierarchy

scores = np.array([[0., 2., -1.], [2., 0., -1.], [-1., -1., 0.]])
model = fit_paper(scores)
partition = model.map_clustering()
log_probabilities = model.pairwise_log_marginals()
samples = model.sample(10, seed=1)
restricted = fit_hierarchy(scores, method="average", temperature=1.0)
```

## Independent-project verification

The repository provides `examples/standalone/`, a separate Pixi environment that
installs the built wheel (not an editable source checkout) with only NumPy/SciPy.
After `pixi run build`, run `pixi run test-library-alone` from the repository root.
The example checks that project/plotting packages are absent and exercises MAP,
marginals, sampling, sparse support, tree inference, preprocessing and acceleration.

## Modules

- `core`: exact flat-partition and tree-trellis inference, MAP, marginals and sampling.
- `paper_model`: explicit expression preprocessing and paper-model/perturb-and-MAP APIs.
- `large`: scalable exact stop/split inference within a supplied hierarchy.
- `supports`: hierarchy and complement-closed sparse-support construction.
- `partition_utils`: reusable mask/partition utilities and the guarded batched MAP accelerator.

Tree inference is a reusable numerical algorithm and remains in the library.
Dataset-specific tree plotting is in the separate `clustering-reproduction`
package under `reproduction/` and is **not** bundled into this library.

The pairwise model uses each unordered within-cluster score once. Full inference
has O(3^n) time and O(2^n) persistent storage; the optional batched accelerator
uses O(3^n) transition memory and is limited to n<=12. Tree-restricted inference
is exact within its allowed tree cuts, not the unrestricted partition posterior.

For nonnegative expression matrices, `preprocess_expression` performs raw-variance
feature selection before a declared log transform. Specify the logarithm base and
offset explicitly for a particular experiment rather than assuming they are universal.
No biological or clinical calibration is implied by model probabilities.
