# greenberg-clustering

An independent Python implementation of exact clustering and uncertainty estimation using the cluster trellis. This repository also reproduces four manuscript figures with Snakemake.

## Install

From the repository root, run `python -m pip install .` with Python 3.11 or newer. Only NumPy and SciPy are required at runtime; Snakemake and the datasets are not needed. See [LIBRARY.md](LIBRARY.md) for usage.

## Reproduce the figures

From the repository root, with [Pixi](https://pixi.prefix.dev/latest/installation/) installed:

```sh
pixi install 
pixi run reproduce
```

The Pixi lockfile targets Intel macOS (`osx-64`). Run `pixi run reproduce-dry-run` to preview the jobs. Figure 1B can take several minutes on the first run.

| Output in `results/paper/` | Description | Individual command |
| --- | --- | --- |
| `figure_1a.svg` | Historical TCGA-BRCA clustering and subtype annotations | `pixi run figure-1a` |
| `figure_1b.svg` | Matched B-ALL clustering: unrestricted vs. average-linkage tree | `pixi run figure-1b` |
| `figure_2.svg` | TCGA pairwise affinities | `pixi run figure-2` |
| `figure_3.svg` | TCGA exact pairwise log marginals | `pixi run figure-3` |

Numerical intermediates go in `results/selected/`. The workflow runs its own input and numerical checks as part of rendering.

## Data and sources

- **TCGA-BRCA:** The 11 original open-access HTSeq–FPKM-UQ expression files (not sequencing reads) are in [`resources/braca/raw/`](resources/braca/raw/). The manifest, sample mapping, and subtype annotations are in [`resources/braca/`](resources/braca/). The heatmaps recompute the affinities and marginals from expression. They do not need the published numerical transcriptions. See [Greenberg et al. (NeurIPS 2018)](https://proceedings.neurips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Paper.pdf) and the [official supplement](https://papers.nips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Supplemental.zip).
- **ETV6::RUNX1 B-ALL:** Figure 1B downloads and checks the SHA-256 of the [public supplementary workbook for Li et al. (2025)](https://www.nature.com/articles/s41467-025-56229-7), caches it in [`resources/ball/`](resources/ball/), and extracts expression, metadata, and mercaptopurine records into `results/selected/etv6/source/`. The workbook contains author-standardized expression for 252 genes across 194 cases, not raw sequencing reads. The workflow filters for available age, sex, white blood cell category, and mercaptopurine measurements. It checks the nine frozen C1–C2 pairs from `resources/ball/matched_pairs.json` against exact sex and white blood cell category matching and a one-year age caliper, then verifies minimum total age gap. Keeping the frozen IDs makes the panel reproducible even if a solver finds a different tied optimum. Drug-response values annotate the figure but are not used for matching or clustering. The gene panel was selected by the authors for differences between C1 and C2, so this is reclustering, not independent subtype discovery.


