# greenberg-clustering

Independent, installable Python reimplementation of **Greenberg et al., Compact Representation of Uncertainty in Clustering (NeurIPS 2018)**. This is not the authors' official software.

## Standalone library and separate reproduction project

There are two independently packaged components:

| Component | Source | Role |
|---|---|---|
| `greenberg-clustering` | `src/greenberg_clustering/` | Reusable paper algorithms; only NumPy/SciPy required |
| `clustering-reproduction` | `reproduction/src/clustering_reproduction/` | BRCA/B-ALL preparation, comparisons, tree plotting and figure generation |

The library wheel can be installed in any other Python project without this repository, its data, or the reproduction package. See **`LIBRARY.md`** for the standalone API. Pixi installs the two local packages independently; dependency direction is reproduction → library, never the reverse.

Use the numerical library without Snakemake or plotting imports:

```python
from greenberg_clustering import ClusterTrellis, fit_paper, preprocess_expression
from greenberg_clustering.large import fit_hierarchy

# `expression` is a real samples-by-features nonnegative matrix.
prepared = preprocess_expression(expression, top_genes=3000, epsilon=1e-16, log_base=2)
full = fit_paper(prepared.scores)
print(full.map_clustering().clusters)
log_pairs = full.pairwise_log_marginals()
restricted = fit_hierarchy(prepared.scores, method="average", temperature=1.0)
```

An independent example project under `examples/standalone/` installs the built wheel with only NumPy/SciPy, without this reproduction package or any plotting stack:

```bash
pixi run build
pixi run test-library-alone
```

The core supports partition functions, MAP, block/group and pairwise marginals, exact posterior sampling, complement-closed sparse supports, and fixed-hierarchy inference. Preprocessing and perturb-and-MAP APIs are retained. Core dependencies are NumPy/SciPy. Plotting/evaluation dependencies belong to the separate reproduction package, not the library.

The cleanup removes **unselected plot producers**, not these algorithms. The numerical demo/evaluators still produce numeric diagnostics but no longer generate the rejected figures. Never describe tree-restricted inference as unrestricted exact inference.

## Reproduce figures 1–8

The retained plots are numbered **1–8 in the selected order**. These project numbers are independent of the original paper's figure numbers. Plot contents/titles are unchanged, and **all plot outputs are centralized in `results/paper/figure_1.*` through `figure_8.*`**.

From this project directory:

```bash
pixi install --locked
pixi run reproduce             # default Snakefile target: exactly the selected figures
pixi run reproduce-dry-run
pixi run verify-figures
pixi run test
```

Each figure has its **own Python script and Snakemake rule**: `scripts/figures/figure_1.py` / `figure_1`, through `scripts/figures/figure_8.py` / `figure_8`. Select one with `pixi run figure-1`, or run `pixi run snakemake --cores 1 figure_1`. The separate project package's installed `clustering-reproduce` CLI dispatches to the same rules, e.g. `clustering-reproduce 1 4 --project-root /path/to/COMP3353`. Run through Pixi in this project to use the locked environment.

| Figure | Output (relative to `results/`) | Script | Rule |
|---|---|---|---|
| 1 | `paper/figure_1.png` | `scripts/figures/figure_1.py` | `figure_1` |
| 2 | `paper/figure_2.png` | `scripts/figures/figure_2.py` | `figure_2` |
| 3 | `paper/figure_3.png` | `scripts/figures/figure_3.py` | `figure_3` |
| 4 | `paper/figure_4.png` | `scripts/figures/figure_4.py` | `figure_4` |
| 5 | `paper/figure_5.png` | `scripts/figures/figure_5.py` | `figure_5` |
| 6 | `paper/figure_6.png` | `scripts/figures/figure_6.py` | `figure_6` |
| 7 | `paper/figure_7.png` | `scripts/figures/figure_7.py` | `figure_7` |
| 8 | `paper/figure_8.png` | `scripts/figures/figure_8.py` | `figure_8` |

For example:

```bash
pixi run figure-1  # Pairwise energies versus exact log marginals
pixi run figure-2  # Digitized published reference
pixi run figure-5  # Original BRCA-11 comparison with subtype annotations
pixi run figure-8  # Matched-18 full-exact versus average-tree comparison
```

PNG/SVG outputs are declared per rule; presentation plots also provide PDF copies. `config/figures.yaml` is the authoritative keep-list. Numerical preparation is separate from rendering, so figure rules do not invoke the old multi-plot experiments. `paper_all` and `presentation_all` are convenience targets for the corresponding four figures each.

## Inputs and interpretation

- **Figures 1, 3 and 4:** recomputed from the same 11 verified historical BRCA HTSeq–FPKM-UQ expression files as Figure 5 (processed expression, not raw sequencing reads). Figure 3 shows affinity scores computed by selecting the 3,000 highest-variance genes, applying `log2(x+1e-16)`, and centering negative Euclidean distances. Figures 1 and 4 run exact inference on those scores. PDF-derived scores and marginals are used only for validation.
- **Figure 2:** redraw of digitized published Figure 3 coordinates, explicitly **not a new perturb-and-MAP simulation**. Its original stochastic scale/settings remain unresolved. The sampling algorithm is still available in the library; only the unselected rerun plot was removed.
- **Figure 5:** verified original historical HTSeq--FPKM-UQ files, not the different current-GDC cohort. `load_original` checks the pinned retirement manifest, file sizes/MD5s, and exact identities. The recovered preprocessing is top-3000 raw-variance selection followed by `log2(x+1e-16)`. These parameter values are empirically supported, not recovered author code. Source subtype annotations preserve their identifier resolution and provenance.
- **Figure 6:** published UMAP coordinates, C1/C2 labels, and available mercaptopurine measurements. This is a source-data redraw, not a Greenberg clustering run or clinical treatment recommendation.
- **Figure 7:** all 194 released ETV6::RUNX1 cases, not a random sample. Average-tree restricted inference and feature baselines use the same source 252-gene matrix. Baseline K is selected by silhouette, not C1/C2 agreement.
- **Figure 8:** the frozen nine matched C1/C2 pairs (18 patients), not a newly optimized subset. Full exact inference is recomputed on identical inputs to the average-tree comparison. Matching uses age, sex, WBC category and drug-measurement availability, never response values. C1/C2 labels define the matching design but do not select local numerical fitting parameters.

The B-ALL source gene panel was selected for C1/C2 differential expression. These are label-conditioned reclustering illustrations, not independent subtype discovery or clinical validation. Dendrogram heights are dissimilarities, not probabilities; diamonds indicate selected MAP blocks, which need not define one horizontal cut.

## Layout

```text
pyproject.toml                             # Standalone numerical-library distribution
LIBRARY.md                                 # Library-only API documentation
src/greenberg_clustering/                  # Generic inference/preprocessing/sampling only
  core.py / large.py / supports.py
  paper_model.py / partition_utils.py
reproduction/pyproject.toml                # Separate project-tooling distribution
reproduction/src/clustering_reproduction/
  original_brca.py                         # Dataset-specific recovery/preparation
  tree_visualization.py                   # Plot geometry, not library tree inference
  experiments/                            # BRCA/B-ALL numerical preparation
  figures/                                # Dataset-specific renderers and project CLI
scripts/figures/                           # One thin adapter per numbered figure
workflow/rules/figures_*.smk                # Separate preparation and figure rules
config/figures.yaml                        # Figure numbers 1–8 and exact paths
resources/                                 # Raw data, manifests, frozen designs, provenance
results/paper/figure_1.* ... figure_8.*     # All plot outputs and companion files
results/selected/                          # Numerical intermediates, not plots
logs/                                      # Execution logs
scripts/verify_selected_figures.py
```

Source code no longer belongs in ignored `results/` directories. Original raw data/provenance are preserved. A full pre-cleanup working-tree archive and previous selected-image copies were saved outside the repository; the cleanup receipt records their location. Previously generated unselected images/reports are historical artifacts, not active workflow targets.

## Numerical and packaging checks

Full subset inference is exponential: the implemented algorithm uses O(3^n) time and O(2^n) persistent storage. Full 194-case inference is not attempted; the 18-case preparation can take several minutes. Positive temperature rescales uncertainty without changing the MAP under a fixed score matrix/support.

Tests include independent partition enumeration, numerical stability, forbidden events, sparse closure, preprocessing, original-data identity checks, and selected-figure regressions. The verification script checks the final keep-list, centralized output paths and source preservation. `pixi run build` builds the standalone numerical library into `dist/`; `pixi run build-reproduction` builds the separate project package into `dist/reproduction/`. Library tests verify that no BRCA, plotting or reproduction module is bundled into the core wheel.

For the source-to-model audit and preserved official paper/supplement URLs, see `docs/paper-method.md` and `resources/paper/`.
