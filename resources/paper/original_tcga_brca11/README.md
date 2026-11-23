# Recovered original BRCA-11 expression data

This directory contains the eleven historical TCGA HTSeq–FPKM-UQ files whose identifiers and computed scores match the experiment in **Greenberg et al., Compact Representation of Uncertainty in Clustering (NeurIPS 2018)**. This is not the separately selected current-GDC cohort and is not expression synthesized from the paper's plots.

## Recovery and verification

The paper's four-character labels are the prefixes of the historical **GDC file UUIDs**, not TCGA patient barcodes. Each label has exactly one prefix match across the official manifest's 11,535 retired BRCA files. The manifest maps files to case and aliquot UUIDs; the sample mapping records the exact biospecimen joins to primary tumors and the public clinical eligibility metadata.

The official manifest was retrieved from the NCI-GDC documentation repository, pinned to commit `c56f810eb575c099722f46debc61760a2b653649`:

https://raw.githubusercontent.com/NCI-GDC/gdc-docs/c56f810eb575c099722f46debc61760a2b653649/docs/Data/Release_Notes/GCv36_Manifests/TCGA-BRCA.tsv

The eleven original files are publicly downloadable from `https://api.gdc.cancer.gov/data/{file_uuid}` despite no longer appearing in the current HTSeq file listing. Every compressed file's MD5 and byte size were checked against that official manifest. No controlled-access token was used.

Raw arrays contain **11 × 60,483 gene rows** with matching ordered Ensembl identifiers. The paper describes approximately 20,000 dimensions; these authoritative files retain all rows, and selecting the 3,000 highest-variance genes from all rows reproduces the published affinities without a gene-annotation filter.

## Empirically recovered preprocessing

1. Select the 3,000 genes with largest raw-expression population variance across these eleven samples.
2. Transform with **`log2(x + 1e-16)`**.
3. Compute negative Euclidean distances and subtract their mean over the 55 unique off-diagonal pairs.
4. Use the library's within-cluster energy model at temperature 1.

The log base and epsilon were recovered by numerical comparison, **not obtained from author source code**. They must not be presented as an independently documented author implementation. There was no fitting of per-patient features or individual pair scores.

Independent recomputation from the downloaded raw files gives:

- 11/11 official MD5 checksums and byte sizes verified.
- 55/55 affinities agree with the published figures to one decimal.
- Maximum affinity error relative to PDF vector-coordinate recovery: approximately **0.00010736**.
- Affinity RMSE: approximately **0.00005733**.
- The library's full exact MAP matches supplementary Section P: cluster sizes **8, 2, 1**.

**Important:** `preprocess_expression()` retains natural-log/epsilon `1e-8` defaults for backwards compatibility. Use `preprocess_expression(expression, top_genes=3000, epsilon=1e-16, log_base=2)` for this recovered cohort. Fresh original-expression figures, full/restricted inference, K-means and kNN-graph spectral comparisons are now generated separately under `results/original_brca11/` with `pixi run original-brca`; older published-score/current-cohort reports remain distinct.

## Files

- `raw/`: eleven original compressed files, preserving the official filenames.
- `official_retirement_manifest.tsv`: complete pinned official BRCA retirement manifest.
- `sample_mapping.json`: paper labels, historical file UUIDs, full TCGA case/sample/aliquot identifiers, and eligibility metadata.
- `original_brca11_expression.npz`: raw `expression`, `gene_ids`, paper `labels`, TCGA `case_ids`, selected indices, `log2_expression`, computed `pairwise_scores`, and computed `pairwise_log_marginals`. Unicode/numeric arrays only; no pickle required.
- `published_55pairs.csv`: previously recovered PDF figure scores used only as independent reference checks.
- `verification.json` and `verification_55pairs.csv`: independently recomputed verification results.
- `verify_original.py`: rerunnable local verification using NumPy/SciPy and the installed project library.

From the COMP3353 project root:

```sh
pixi run python resources/paper/original_tcga_brca11/verify_original.py
```

Load the actual expression vectors:

```python
import numpy as np

data = np.load('resources/paper/original_tcga_brca11/original_brca11_expression.npz', allow_pickle=False)
X = data['expression']          # (11, 60483), original FPKM-UQ
Y = data['log2_expression']     # (11, 3000), recovered preprocessing
labels = data['labels']         # a8f5, 6a88, ...
```

These are processed, open-access gene-expression measurements, not raw sequencing reads. Library code remains an independent reimplementation, not an author-released package.
