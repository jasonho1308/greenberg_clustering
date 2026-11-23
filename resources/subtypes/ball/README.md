# B-ALL molecular/cytogenetic subtype benchmark

**Ready for sample-level analysis, not a verified independent-patient benchmark.**

`prepared.npz` contains 330 GEO samples × 22,283 original GPL96 probe sets from GSE33315. Load with `numpy.load(path, allow_pickle=False)`. Keys: `expression` (float64, samples × features), `sample_ids`, `labels`, `feature_ids` (Unicode). There is deliberately **no `patient_ids` field**: no explicit patient mapping was established. Unique sample titles/GSM accessions are not evidence of unique patients, so the preference for ≥100 verified independent patients remains unfulfilled.

| Provider-derived class | GEO samples |
|---|---:|
| High-hyperdiploid | 116 |
| ETV6-RUNX1 | 99 |
| TCF3-PBX1 | 40 |
| MLL-rearranged | 29 |
| BCR-ABL1 | 23 |
| Hypodiploid | 23 |

## Expression scale — important

**These values are NOT already log transformed.** The provider reports MAS5.0 signal intensities, global scaling to a trimmed mean target intensity of 500. The original intensities are preserved exactly (range 0.1–334867.9). Preparation only subsets samples and transposes. Any downstream log2 transform must be explicit, label-blind, and reported separately; do not double-log a downstream transformed copy. No feature filtering, gene mapping, imputation, scaling, or batch correction was applied. All original probe sets, including controls, remain in original series-matrix order.

## Labels and exclusions

The label field is `!Sample_characteristics_ch1` → `subtype`, with an exact `!Sample_description` gate confirming the B-precursor molecular/cytogenetic class. Titles/prefixes, cohort IDs, normal-cell types, and lineage are not label truth. These are six provider genomic/cytogenetic classes, not an exhaustive modern taxonomy. In particular, MLL-rearranged and hypodiploid remain broad categories.

Excluded 245 source samples: miscellaneous-karyotype B-ALL 153; T-ALL 83; MLL-rearranged **T-lineage** ALL 1 (`GSM705866`, despite `subtype: 4_MLL`); normal marrow 8. No verified repeat patient identifiers were available to remove; no patient deduplication is claimed. GSE28497 overlaps this series and GSE122505 is a reanalysis, so those accessions must not be used as independent external validation without a separate identity audit. GSE270185 was not used.

## Evidence and verification

- `raw/GSE33315_series_matrix.txt.gz`: freshly fetched over certificate-verified HTTPS; SHA256 matches the discovery cache exactly. Table begin/end lines: 77/22362, 22,283 data rows, 575 source samples.
- `raw/GSE33315_series.soft.txt`: independently fetched series description and complete sample list, verified to match matrix header order.
- Seven valid original GEO sample SOFT records cover all six retained categories plus the excluded MLL T-lineage case. Their complete 22,283-row values were joined by exact probe IDs and compared against the matrix. Some AFFX controls have different row ordering in individual SOFT records; validation uses exact identifiers, never positional assumptions. NPZ preserves matrix feature order.
- An exploratory GSM705535 request returned HTTP 200 HTML rather than a GEO record. It is explicitly marked invalid/not used in `source_receipts.json`; HTTP status alone was not treated as validation.
- `samples.tsv`: the 330 retained samples, exactly matching NPZ row order and labels, with original sample metadata fields.
- `source_samples.tsv`: all 575 source samples, original metadata and inclusion/exclusion decisions.
- `excluded_samples.tsv`: all 245 exclusions and reasons.
- `cohort.json`: counts, precise label mapping, source paths/hashes, preprocessing evidence, identity/dedup limitations, validation assertions.
- `source_receipts.json`: URLs, HTTP status, byte counts, SHA256, certificate verification, retrieval timestamps, body validation.
- `verification.json`: executed NPZ reread assertions and output hash.

Rebuild locally from saved primary bytes with project Pixi: `pixi run python resources/subtypes/ball/prepare.py`. No package installation or library/workflow edits were made. The script rereads NPZ with pickle disabled and asserts full expression equality to the exact original-order source subset plus exact sample, label, and feature joins.
