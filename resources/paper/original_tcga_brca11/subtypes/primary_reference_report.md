# Canonical single-source intrinsic-subtype references: original BRCA-11

## Updated finding

All eleven original RNA aliquots have nonmissing molecular-subtype annotations in **one official GDC publication resource associated with Thorsson et al. (2018)**: `TCGASubtype.20170308.tsv`, described by GDC as annotated TCGA subtypes by Noushmehr and Malta.[6][7]

This supersedes the initial mixed-source annotation report. In particular, **a8f5 does not require supplementation from the 2021 Regondi publication**: its exact original RNA aliquot is explicitly annotated `Basal` / `BRCA.Basal` in this 2018 resource.[7]

The subtype values are unchanged from the initial report; only their provenance has become stronger and consistent across the cohort.

## Exact reference values

| Paper label | TCGA case | `Subtype_mRNA` | `Subtype_Selected` | Display label |
|---|---|---|---|---|
| a8f5 | TCGA-B6-A402 | Basal | BRCA.Basal | Basal-like |
| 6a88 | TCGA-BH-A0BW | Basal | BRCA.Basal | Basal-like |
| 7b57 | TCGA-S3-AA14 | LumA | BRCA.LumA | Luminal A |
| 73ac | TCGA-E2-A15O | LumA | BRCA.LumA | Luminal A |
| 28a2 | TCGA-A2-A259 | LumA | BRCA.LumA | Luminal A |
| c532 | TCGA-A2-A3XZ | Her2 | BRCA.Her2 | HER2-enriched |
| 200e | TCGA-BH-A0B0 | LumA | BRCA.LumA | Luminal A |
| 62da | TCGA-A2-A0YF | LumA | BRCA.LumA | Luminal A |
| 0232 | TCGA-BH-A0AV | Basal | BRCA.Basal | Basal-like |
| 74ca | TCGA-BH-A209 | LumB | BRCA.LumB | Luminal B |
| d6fa | TCGA-GM-A2DO | LumB | BRCA.LumB | Luminal B |

These values are literal extractions from the GDC table; display names expand the abbreviations without changing the categories.[7]

## Independent verification

The downloaded table contains 7,734 source rows, and its MD5 and byte size match the official GDC open publication manifest.[7][8]

For each of our eleven specimens, the entire `pan.samplesID` RNA aliquot barcode matches the original expression mapping exactly—not just its case ID or sample prefix. Every match is unique, has `cancer.type = BRCA`, and has primary-tumor sample-type code `01`.[7]

For a8f5, the full matched identifier is **`TCGA-B6-A402-01A-11R-A239-07`**, with `Subtype_mRNA = Basal` and `Subtype_Selected = BRCA.Basal`.[7]

The eight nonmissing Xena calls and ten nonmissing cBioPortal calls agree with this complete reference. Their missing a8f5 value was a source-coverage difference, not evidence of disagreement with the GDC annotation.[1][3][7]

Integrity: **603,836 bytes**, MD5 `d0a6054b799a8a61488636ad400c3af9`, SHA-256 `1631cf7dd1324074957b42ee2ecd556b24d0977e5b2b2fb10c891c641994eb94`.[7][8]

## Interpretation limits

The source fields are literally named **`Subtype_mRNA`** and **`Subtype_Selected`**, not `PAM50`. They provide published curated molecular/intrinsic-subtype reference annotations; a particular per-row PAM50 implementation, normalization, or classifier version has not been independently verified here.[7]

`Her2` is a molecular-subtype annotation, not a substituted HER2 immunohistochemistry result.[7]

These reference labels do not turn our unsupervised clustering into a clinically validated diagnostic classifier. They do allow a consistent-source external-label comparison across all eleven original samples.

The original MAP/reference contingency remains: a8f5 alone is basal-like; the other two basal-like specimens form the two-member MAP group; the eight-member MAP group contains five luminal A, two luminal B, and one HER2-enriched specimen. This is a summary of the stored MAP assignments joined to the source annotations, not a refit.[7]

## Canonical artifacts

- `reference_labels_primary_2018.csv`: full RNA aliquot IDs, exact source columns, display labels, and source line numbers for all eleven specimens.
- `TCGASubtype.20170308.tsv`: original complete GDC table.
- `PanCan-panimmune_Open_GDC-Manifest_2_0.txt`: official integrity manifest.
- `primary_2018_verification.json`: independently repeated downloads, integrity checks and exact-aliquot matching.

The older cross-study table is retained as a historical lookup record; use the new primary-2018 CSV for subsequent annotation or evaluation. Existing expression values and fitted cluster assignments were not modified.
