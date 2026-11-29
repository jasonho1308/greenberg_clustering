# greenberg-clustering

An independent Python implementation of exact clustering and uncertainty estimation using the cluster trellis. This repository also rebuilds six figure panels with Snakemake.

## Install

From the repository root, run `python -m pip install .` with Python 3.11 or newer. Only NumPy and SciPy are required at runtime; Snakemake and the datasets are not needed. See [LIBRARY.md](LIBRARY.md) for usage.

## Figures and original-paper numbering

| Repository figure | Original paper | What it shows | Run individually |
| --- | --- | --- | --- |
| [1A](figures/figure_1a.png) | No corresponding figure | BRCA clustering and subtype annotations | `pixi run figure-1a` |
| [1B](figures/figure_1b.png) | No corresponding figure | Matched B-ALL clustering: unrestricted vs. average-linkage tree | `pixi run figure-1b` |
| [2](figures/figure_2.png) | **Figure 4** | Heatmap of TCGA pairwise affinities | `pixi run figure-2` |
| [3](figures/figure_3.png) | **Figure 5** | Heatmap of exact TCGA pairwise log marginals | `pixi run figure-3` |
| [4](figures/figure_4.png) | **Figure 2** | Pairwise energies vs. exact log marginals, recomputed from BRCA expression | `pixi run figure-4` |
| [5](figures/figure_5.png) | **Figure 3** | Fresh Perturb-and-MAP estimates vs. exact log marginals | `pixi run figure-5` |

<details>
<summary>Figure 2 — Pairwise affinities (paper Figure 4)</summary>

![Heatmap of TCGA pairwise affinities](figures/figure_2.png)

</details>

<details>
<summary>Figure 3 — Exact log marginals (paper Figure 5)</summary>

![Heatmap of exact TCGA pairwise log marginals](figures/figure_3.png)

</details>

<details>
<summary>Figure 4 — Pairwise energies vs. exact log marginals (paper Figure 2)</summary>

![Pairwise energies versus exact log marginals recomputed from BRCA expression](figures/figure_4.png)

</details>

<details>
<summary>Figure 5 — Perturb-and-MAP vs. exact log marginals (paper Figure 3)</summary>

![Fresh Perturb-and-MAP estimates versus exact log marginals](figures/figure_5.png)

**Why it differs from the paper:** The paper does not specify enough numerical settings to reproduce the exact points. This fresh run uses RMS-scaled affinities and 100 Perturb-and-MAP draws with seed 2018. The scaling affects both axes, and the random draws affect the vertical estimates.

</details>

## Reproduce the figures

From the repository root, with [Pixi](https://pixi.prefix.dev/latest/installation/) installed:

```sh
pixi install 
pixi run reproduce
```

The Pixi lockfile targets Intel macOS (`osx-64`). Run `pixi run reproduce-dry-run` to preview the jobs. Figure 1B can take several minutes on the first run.

The workflow writes PNG and SVG files to `results/paper/` and numerical intermediates to `results/selected/`. The PNGs in `figures/` are snapshots for viewing on GitHub.

## Data and sources

- **TCGA-BRCA:** The 11 original open-access HTSeq–FPKM-UQ expression files (not sequencing reads) are in [`resources/braca/raw/`](resources/braca/raw/). The manifest, sample mapping, and subtype annotations are in [`resources/braca/`](resources/braca/). The heatmaps recompute the affinities and marginals from expression. They do not need the published numerical transcriptions. See [Greenberg et al. (NeurIPS 2018)](https://proceedings.neurips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Paper.pdf) and the [official supplement](https://papers.nips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Supplemental.zip).
- **ETV6::RUNX1 B-ALL:** Figure 1B downloads and checks the SHA-256 of the [public supplementary workbook for Li et al. (2025)](https://www.nature.com/articles/s41467-025-56229-7), caches it in [`resources/ball/`](resources/ball/), and extracts expression, metadata, and mercaptopurine records into `results/selected/etv6/source/`. The workbook contains author-standardized expression for 252 genes across 194 cases, not raw sequencing reads. The workflow filters for available age, sex, white blood cell category, and mercaptopurine measurements. It checks the nine frozen C1–C2 pairs from `resources/ball/matched_pairs.json` against exact sex and white blood cell category matching and a one-year age caliper, then verifies minimum total age gap. Keeping the frozen IDs makes the panel reproducible even if a solver finds a different tied optimum. Drug-response values annotate the figure but are not used for matching or clustering. The gene panel was selected by the authors for differences between C1 and C2, so this is reclustering, not independent subtype discovery.

## Reference

Greenberg, C. S., Monath, N., Kobren, A., Flaherty, P., McGregor, A., & McCallum, A. (2018). [Compact Representation of Uncertainty in Clustering](https://proceedings.neurips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Paper.pdf). *Advances in Neural Information Processing Systems*, 31.

