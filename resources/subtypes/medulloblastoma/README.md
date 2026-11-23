# GSE37418 medulloblastoma molecular subgroup benchmark

Ready-to-use artifact: `prepared.npz` with `expression` float64 shape (73, 54675), `sample_ids` Unicode (73,), `labels` Unicode (73,), and `feature_ids` Unicode (54675,). Load with `numpy.load(..., allow_pickle=False)`.

## Source and eligibility

GEO describes 76 pediatric medulloblastoma expression samples, on GPL570 (Affymetrix Human Genome U133 Plus 2.0).[1][3]

All 76 source samples are described as untreated primary tumors in the sample metadata.[3]

Labels come only from the provider's `subgroup` characteristic, cross-checked exactly between matrix and family SOFT, not inferred from expression or clustering.[2][3]

The original metadata contain G4=39, G3=16, SHH=10, WNT=8, U=2, SHH OUTLIER=1.[2][3] The canonical cohort retains every exact G4/G3/SHH/WNT sample, translating G3/G4 to Group3/Group4, giving 73 samples. Three provider-unknown/ambiguous samples are excluded: GSM918618 (U), GSM918644 (U), GSM918628 (SHH OUTLIER).[2][3] No normals or expression-outlier exclusions were applied.

## Expression scale

The provider states MAS 5.0 with global scaling to trimmed mean target intensity 100. The SOFT VALUE description explicitly states natural-log start transformation `ln(signal +20)`.[3] The artifact preserves these already-normalized, already-log values without another log, standardization, imputation, feature filtering, or gene mapping. All 54,675 original probe set rows are kept; these are not 54,675 distinct genes. Matrix values exactly match family-SOFT values after joining by GSM and probe ID, despite SOFT's differing feature order.

## Independence limitation

No explicit patient/subject/donor ID or patient-to-sample mapping was supplied in the primary matrix or family SOFT.[2][3] GSM IDs and SJMB titles are each unique; no exact duplicate expression profiles were detected. This does **not** verify distinct patients. `source_title` preserves SJMB identifiers without calling them patient IDs. No `patient_ids` array is emitted. Report sample-level clustering observations, not verified patient-independent classification or clinical validation.

## Files and verification

- `samples.tsv`: 73 retained samples in NPZ row order, source labels and metadata.
- `source_samples.tsv`: all 76 source samples with inclusion flags and explicit reasons.
- `sample_metadata.json`: complete sample metadata extracted from family SOFT.
- `cohort.json`: source/transformation/platform/counts/classes/exclusions/independence/schema.
- `GSE37418_series_matrix.txt.gz`, `GSE37418_family.soft.gz`, `GSE37418_series_metadata.txt`: original retrieved source bodies, unchanged.
- Each source has a `.http.json` receipt containing requested/final URLs, HTTP status, UTC retrieval time, headers, size, SHA256 and TLS-verification status. All requests used normal certificate verification and returned HTTP 200.
- `artifacts.sha256.json`: file integrity manifest, excluding itself and verification report.
- `verification.json`: executed verification result, including exact checks of all 4,155,300 source expression cells, complete sample metadata correspondence, all-source accounting, finite values and final NPZ reloading with no pickle.
- `prepare_benchmark.py`: reproducible parser/preparer/verifier. Run with the project environment: `pixi run --manifest-path /Users/jason/Documents/Code/HKU/COMP3353/pixi.toml python /Users/jason/Documents/Code/HKU/COMP3353/resources/subtypes/medulloblastoma/prepare_benchmark.py`.

No library, environment, or workflow edits/installations were required. This is a subgroup-labelled unsupervised clustering benchmark, not a supervised classification result.

## Sources

[1] https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37418
[2] https://ftp.ncbi.nlm.nih.gov/geo/series/GSE37nnn/GSE37418/matrix/GSE37418_series_matrix.txt.gz
[3] https://ftp.ncbi.nlm.nih.gov/geo/series/GSE37nnn/GSE37418/soft/GSE37418_family.soft.gz
