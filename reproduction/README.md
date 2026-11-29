# Project reproduction tooling

This is a **separate package** from the reusable `greenberg-clustering` library.
It contains the BRCA/B-ALL experiments, source-data preparation, baseline
comparisons, plotting helpers, and renderers for the four manuscript figures/panels.

- Import name: `clustering_reproduction`
- Local source: `reproduction/src/clustering_reproduction/`
- Pixi installs this package and the core library independently in editable mode.
- The core library never imports or depends on this package.
- Dataset paths and numerical/plot artifacts are relative to an explicitly supplied
  project root; no raw files are bundled into either package wheel.

From the repository root, `pixi run reproduce` executes the declared Snakemake
workflow. Its preparation and plotting scripts are in `workflow/scripts/`. The SVG outputs
and their companion files are under `results/paper/` with stems `figure_1a`,
`figure_1b`, `figure_2`, and `figure_3`.
Numerical intermediate files stay under `results/selected/`.

The library-only API and package documentation are in the root `LIBRARY.md`.
