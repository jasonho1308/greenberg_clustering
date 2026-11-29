# Reproduce the manuscript figures

The experiment workflow is in the separate `clustering-reproduction` package. You do not need it to [install or use the numerical library](installation.md).

## Run the workflow

With Pixi installed, run from the repository root:

```bash
pixi install --locked
pixi run reproduce
pixi run verify-figures
```

The checked-in Pixi lockfile targets Intel macOS (`osx-64`). Use `pixi run reproduce-dry-run` to see the planned jobs without executing them. The first build of the matched 18-case analysis can take several minutes because it runs unrestricted inference.

| Figure | Output under `results/paper/` | Run individually |
| --- | --- | --- |
| 1A | `figure_1a.svg` — TCGA breast tumor clustering and subtype annotations | `pixi run figure-1a` |
| 1B | `figure_1b.svg` — matched B-ALL clustering, unrestricted versus average-linkage tree restriction | `pixi run figure-1b` |
| 2 | `figure_2.svg` — TCGA affinities (Greenberg et al.'s Figure 4) | `pixi run figure-2` |
| 3 | `figure_3.svg` — TCGA exact pairwise log marginals (Greenberg et al.'s Figure 5) | `pixi run figure-3` |

The default workflow generates only these four figure assets and their companion files. Numerical intermediates go in `results/selected/`. To regenerate the average-linkage analysis of all 194 B-ALL cases without plots, run `pixi run snakemake --cores 1 prepare_etv6_inference`.

## Interpret the experiments

The TCGA heatmaps are computed from the recovered historical expression files. Scores and marginals extracted from the original paper are used for verification, not as inputs to the heatmaps. See the [method audit](paper-method.md) for preprocessing, source provenance, and validation details.

The B-ALL analysis uses a gene panel selected for differential expression between the published C1/C2 groups. It evaluates reclustering on that panel, not independent subtype discovery. The matched subset was chosen without using the measured drug-response values, and the response values shown in Figure 1B are annotations, not clustering inputs.

## Run checks

Use `pixi run test` for the repository test suite. To check that the library wheel works independently of the experiment packages, run `pixi run build` followed by `pixi run test-library-alone`.
