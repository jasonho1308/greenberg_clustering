# greenberg-clustering

An installable, independent implementation named after first author Craig S. Greenberg. Import it as `greenberg_clustering`; it is **not official author-released software**.

Python implementation of the **flat-partition cluster trellis** in Greenberg, Monath, Kobren, Flaherty, McGregor & McCallum, NeurIPS 2018.[1]

This is an independently written implementation, not the authors' original code. The attached main paper is the implementation reference. Original 2018 experimental file identities and the historical expression matrix are not confirmed. The default synthetic demonstration is **not a reproduction of the paper's TCGA patient experiment**. A separate real-data workflow now downloads current public TCGA data and evaluates the library; its reproduction limits are explicit in the generated report.

## Library versus workflow

- **Library:** `src/greenberg_clustering/`, installed from `pyproject.toml`; core inference depends only on NumPy and SciPy, with no Snakemake, HTTP or TCGA dependency.
- **Optional evaluation module:** `greenberg_clustering.evaluation`; provides the benchmark/perturb-and-MAP utilities independently of Snakemake.
- **Workflow:** `workflow/Snakefile` plus `workflow/rules/*.smk` and thin `workflow/scripts/` adapters. It only prepares data, calls the library and reports results.
- **Configuration:** `config/config.yaml`, validated by `workflow/schemas/config.schema.yaml`.
- **Retrieved resources:** `resources/tcga/`; **derived arrays/reports:** `results/tcga/`; **logs:** `logs/tcga/`.

```python
import numpy as np
from greenberg_clustering import ClusterTrellis

model = ClusterTrellis.from_pairwise(np.array([[0., 1.], [1., 0.]]))
print(model.map_clustering().clusters)
print(model.pairwise_marginals())
```

The distribution builds to `dist/greenberg_clustering-0.1.0-py3-none-any.whl`. It is tested from the wheel outside this directory, without importing any workflow dependencies.

## Real TCGA experiments via standard Snakemake

```bash
pixi install --locked
pixi run tcga-dry-run
pixi run tcga-fetch       # public open-access summaries + checksum verification
pixi run tcga             # preprocess -> call library -> evaluate -> report
```

Snakemake automatically discovers `workflow/Snakefile` from the project root. Pixi manages the locked software environment; separate Conda environments are intentionally not duplicated (`workflow/envs/README.md`).

Default cohorts are the paper-eligible **11 Stage I BRCA cases**, **12 primary tumors across BRCA/KIRC/LUAD**, and **12 distinct KIRC tumor/normal cases**. These use current STAR FPKM-UQ, not the unconfirmed historical expression matrix. No patient is repeated across the selected cohorts. Metadata snapshots, exact UUID joins, raw tables, expected/observed MD5 and SHA-256 receipts are preserved.

The protocol keeps the literal paper-described kernel separate from a declared median-bandwidth/unit-SD extension and a fixed temperature sensitivity grid. Comparisons include exact inference, tree/paired-atom support, pairwise Gumbel perturb-and-MAP, exact posterior Monte Carlo, KMeans, Ward and average linkage. K is selected by silhouette, not external labels. Paper-cohort subtype ARI is left missing because no subtype truth is supplied.

Read **`results/tcga/report.html`** or **`results/tcga/report.md`** for actual measured results and caveats; **`results/tcga/evaluation.csv`** contains every method/setting. These small exploratory subsets are not a clinical or held-out prediction benchmark.

## Run with Pixi

```bash
cd /Users/jason/Documents/Code/HKU/COMP3353
pixi install --locked
pixi run test
pixi run demo
```

`pixi.toml` and `pixi.lock` define the project environment. No global Python installation is modified. The generated manifest currently targets `osx-64`, matching the execution environment.

The default demo uses 11 synthetic observations and writes:

- `results/summary.json`: inputs/settings, log partition functions, MAP partitions, expected number of clusters, execution time, and retained full-model probability mass of each sparse support.
- `results/scores.csv`: signed pairwise affinities used in the run.
- `results/pairwise_exact.csv`: exact same-cluster posterior probabilities.
- `results/pairwise_sparse.csv`: probabilities under the paired-atom restricted support.
- `results/pairwise_tree.csv`: probabilities under the hierarchical tree-cut support.
- `results/uncertainty.png`: affinities and the three posterior heatmaps.

Observation indices are **zero-based**. Seed 3353 makes the synthetic input reproducible; timing is machine-dependent.

## What is implemented

| Paper component | Code |
| --- | --- |
| Cluster-factorized energy model (section 2) | Arbitrary per-cluster log energies |
| Partition function (section 3.1, Algorithm 1) | `ClusterTrellis.fit()`, `.log_partition` |
| Maximum-energy/MAP partition (section 3.2) | `.map_clustering()` with backpointers |
| Exact-block marginals (section 3.3) | `.cluster_marginal(mask)`, `.cluster_log_marginal(mask)` |
| Same-cluster group/pair marginals (section 3.3) | `.together_marginal(mask)`, `.pairwise_marginals()` |
| Complement-closed sparse support (section 4.1) | `ClusterTrellis.sparse(...)`, explicit closure validation |
| Hierarchical support discussed in section 4 | `TreeTrellis`, specialized stop-or-split inference |
| Correlation clustering model | `correlation_log_energies(...)` |
| Additional utility | Exact posterior sampling via `.sample(...)` |

The full trellis represents subsets as integer bitmasks and does **not** enumerate Bell(n) partitions or materialize trellis edges. Exhaustive partition enumeration appears only in tests as an independent correctness oracle.

### Core recurrence

For a fixed anchor `a` in a nonempty subset `S`, the block containing `a` uniquely identifies one term in the recurrence:[1]

```text
Z(empty) = 1
Z(S) = sum over C subset S with a in C: E(C) * Z(S minus C)
```

The implementation uses the least-significant set bit as anchor, memoizes all subset values bottom-up, and evaluates sums with stable log-addition. Replacing the sum by a maximum gives MAP inference and a backpointer for the chosen block.[1]

This is **not** the binary-split recurrence for distributions over hierarchical clusterings. Summing arbitrary binary decompositions would count a flat partition multiple times.

For an exact block `C`, its marginal is:[1]

```text
P(C appears as one complete block) = E(C) * Z(D minus C) / Z(D)
```

For a nonempty group `X`, the same-cluster probability sums exact-block marginals over all supersets of `X`.[1] A superset zeta transform caches all full-trellis group queries in `O(n 2^n)` time after block marginals are available. This transform and exact posterior sampling are implementation utilities beyond the paper's basic recurrence.

### Exact block vs. same-cluster probability

```python
import numpy as np
from greenberg_clustering import ClusterTrellis, bitmask

# Uniform weight on each partition of three items: Bell(3) = 5.
trellis = ClusterTrellis(np.zeros(8))
pair = bitmask([0, 1])
print(trellis.cluster_marginal(pair))  # 0.2: block {0,1}, with {2} separate
print(trellis.together_marginal(pair)) # 0.4: also includes block {0,1,2}
print(trellis.map_clustering().clusters)
print(trellis.sample(3, seed=3353))
```

Cluster masks must be nonempty dataset subsets. A partition is an iterable of disjoint masks that covers the full dataset. `bitmask` rejects duplicate indices. Empty datasets are supported by the inference classes: the unique empty partition has `log Z = 0`.

## Correlation clustering: explicit score convention

For symmetric signed affinities `w[i,j]` with a zero diagonal, the default unnormalized partition log weight is:

```text
log weight(partition) = (sum within-cluster w - sum across-cluster w) / temperature
```

This follows the within-minus-across correlation clustering objective described in the main paper.[1] To make it cluster-factorized, define:

```text
log E_D(C) = (internal_edges(C) - 0.5 * cut_edges(C)) / temperature
           = (2 * internal_edges(C) - 0.5 * sum of row_sums for i in C) / temperature
```

Summing these block scores counts within edges once and across edges negatively once. The dataset-dependent constant is retained, so the reported `log Z` is for the stated objective, not a silently shifted one. Singleton cluster energies therefore need not equal 1.

`objective="within"` instead uses only the internal-edge sum. **These conventions give different probabilities at the same temperature**, because the within-minus-across objective equals twice the internal-edge sum minus the sum of all pairwise scores. The score convention is exposed rather than hidden in a scale factor.

```python
import numpy as np
from greenberg_clustering import ClusterTrellis

scores = np.array([[0.0, 2.0, -1.0],
                   [2.0, 0.0,  0.5],
                   [-1.0, 0.5, 0.0]])
trellis = ClusterTrellis.from_pairwise(scores, temperature=1.0)
print(trellis.log_partition)
print(trellis.map_clustering())
print(trellis.pairwise_marginals())
```

The separate `.from_function(n_items, callback)` constructor accepts any cluster log-energy function. Use `-np.inf` to forbid a cluster. NaN and positive infinity are rejected. When no positive-energy partition exists, `log_partition` is `-inf`, and normalized queries/MAP raise `ValueError` rather than returning invalid probabilities.

## Sparse inference: two distinct families

### Complement-closed sparse trellis

The paper assigns zero energy to omitted clusters and requires recursive complement closure for its generic sparse recurrence.[1] `ClusterTrellis.sparse(n_items, {mask: log_energy, ...})` validates:

- Every retained mask is a nonempty subset of the dataset.
- The full-dataset root is retained (except for the empty dataset).
- For each retained proper inclusion `A subset B`, `B minus A` is retained.

The recurrence is exact for the resulting **restricted-support distribution**. Its marginals are renormalized on that support, not lower bounds on the full-model marginals. Nonclosed families are rejected. `.subset_log_partition()` only accepts retained vertices or the empty subset in sparse mode.

The demo uses all unions of fixed adjacent pairs of observations (plus a final singleton when needed). This is complement-closed, but **deliberately only an illustrative sparsification**: arbitrary paired atoms can discard most of the full posterior mass. Inspect the recorded retained probability mass instead of assuming that fewer vertices imply a good approximation.

### Hierarchical tree cuts

A hierarchy is generally not complement-closed. `TreeTrellis` therefore uses its own recurrence: either retain an internal node as one block, or partition **all** its children. For a leaf, only retaining the leaf is allowed. Trees with more than two children per internal node are supported. Leaves can be indivisible multi-observation blocks.

The tree-cut partition function is computed bottom-up; exact-block marginals use top-down reach probabilities. This handles the same zero-energy convention without creating arbitrary residual subsets. The demo builds an average-linkage hierarchy from score-derived dissimilarities; this is a chosen demo heuristic, not a claim about the authors' sparsification procedure.

## Your own data

CSV files must contain only numeric entries, with no header or identifier column; NPY files must be numeric arrays. Affinity matrices must be square, symmetric, finite, and have a zero diagonal.

```bash
pixi run python demo.py --scores affinities.csv --temperature 0.8 --output-dir results/my-affinities
pixi run python demo.py --scores affinities.npy --objective within --output-dir results/within
```

For nonnegative expression data in **samples x genes** orientation:

```bash
pixi run python demo.py --expression expression.csv --top-genes 3000 --epsilon 1e-8 --score-scale 1 --output-dir results/expression
```

This selects features by variance before taking `log(x + epsilon)`, computes `exp(-Euclidean distance)` between samples, and subtracts the mean off-diagonal similarity, following the outline in section 5.2.[1] `epsilon`, optional score scaling, and the objective convention are recorded explicitly. Underflow of exponentiated large distances may make similarities uninformative; inspect the saved score matrix. The original 2018 expression matrix and fully specified experimental configuration are not bundled, so this direct CSV path is a reusable preprocessing example, **not a validated clinical pipeline or a reproduction of the published figures**. The separate Snakemake workflow downloads and records a current-GDC eligibility-matched cohort.

## Complexity and numerical limitations

- Full trellis: **O(3^n) time and O(2^n) persistent storage**, consistent with the core result in the paper.[1] This implementation fills all subset tables to make complement marginals immediately available.
- Building all pairwise-model cluster energies: `O(n 2^n)` time using a subset recurrence.
- Sparse implementation: no full powerset allocation, but closure validation and candidate scanning take **O(|V|^2)** worst-case time here, with `O(|V|)` persistent inference tables. This simple Python implementation does **not** claim the paper's sharper sparse-time bound.
- Tree partition/MAP inference: linear in tree nodes/edges, apart from mask-validation bit operations. Pairwise materialization also costs up to `O(sum_C |C|^2)` plus the output's `O(n^2)` space.
- Log space avoids exponentiating enormous unnormalized weights. Returned ordinary probabilities can still underflow for extremely improbable events; use `.cluster_log_marginal()` when appropriate. Standard floating-point precision still applies.
- The default `max_items=18` is an allocation guard, **not** a promise of reasonable runtime at 18. Start around 10–12 observations. Sparse and tree constructors do not allocate a dense powerset.
- MAP ties choose the smallest anchor-containing cluster mask; tree ties prefer stopping at the current node.

## Verification

`tests/test_cluster_trellis.py` uses independently enumerated set partitions as the small-instance oracle. It checks partition functions, MAP weights and valid partitions, block/group/pair marginals, Bell-number cases, correlation objective scaling/constants, forbidden clusters and numerical stability, sparse support equivalence, hierarchical cuts, validation, and sampling. `tests/test_demo.py` exercises CSV/NPY input, expression preprocessing, and output artifacts.

Actual execution evidence is saved under `results/verification/`; the default demo output is under `results/`. These files report actual local runs, not fabricated paper measurements.

## Sources

[1] https://proceedings.neurips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Paper.pdf — Compact Representation of Uncertainty in Clustering (NeurIPS 2018)
