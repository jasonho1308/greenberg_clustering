# Project reproduction tooling

This is a **separate package** from the reusable `greenberg-clustering` library.
It contains the BRCA/B-ALL experiments, source-data preparation, baseline
comparisons, plotting helpers, and the eight retained figure renderers.

- Import name: `clustering_reproduction`
- Local source: `reproduction/src/clustering_reproduction/`
- Pixi installs this package and the core library independently in editable mode.
- The core library never imports or depends on this package.
- Dataset paths and numerical/plot artifacts are relative to an explicitly supplied
  project root; no raw files are bundled into either package wheel.

From the repository root, `pixi run reproduce` executes the declared Snakemake
workflow. The plotting scripts remain under `scripts/figures/`, and all retained
PNG/SVG/PDF outputs are under `results/paper/figure_1.*` through `figure_8.*`.
Numerical intermediate files stay under `results/selected/`.

The library-only API and package documentation are in the root `LIBRARY.md`.
