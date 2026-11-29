# Paper method: source-to-implementation audit

## Confirmed energy model

The official 2018 supplementary Appendix B/B.1, printed pp.12–13, defines the Gibbs energy by exponentiating the sum of within-cluster affinities. Each unordered pair is counted once, and a singleton has log energy zero.[1]

$$\log E(C)=\sum_{i<j,\ i,j\in C}w_{ij},\qquad P(\mathcal C)=\frac{\exp(\sum_{C\in\mathcal C}\log E(C))}{Z(D)}.$$

Its signed-agreement description distinguishes **positive within** and **negative across** edges; it does not define all-within-minus-all-across as the Gibbs score. Fact 6 relates signed agreement to the within sum by an additive constant.[1]

`correlation_log_energies`, `ClusterTrellis.from_pairwise`, `fit_paper`, the demo and all evaluators implement this within-only pairwise energy. There is no alternative objective selector. Independent enumeration checks every block energy and resulting partition probability; rejection tests ensure removed selectors cannot reactivate another model.

## Packaging boundary

The reusable implementation is packaged independently under `src/greenberg_clustering/` with only NumPy/SciPy dependencies. BRCA/B-ALL-specific preparation, evaluation and tree rendering live in the separate `clustering-reproduction` package under `reproduction/`. Numerical tree inference remains part of the generic paper library. The four manuscript plot outputs are centralized under `results/paper/` as `figure_1a`, `figure_1b`, `figure_2`, and `figure_3`.

## Algorithms

The implementation uses anchored-subset partition/MAP inference and exact block marginals.[2] Cluster log energies use supplementary Fact 7 / Algorithm 3's memoized identity, rather than resumming every edge for each subset.[1]

For two distinct members i,j of C:

$$\ell(C)=\ell(C\setminus\{i\})+\ell(C\setminus\{j\})-\ell(C\setminus\{i,j\})+w_{ij}.$$

The internal empty-set score is zero for this construction, but the empty set is not an allowable cluster. Production partition inference remains O(3^n); scalar energy construction is O(2^n) after reading the matrix. No Bell-number list of partitions is materialized in production.

## Experimental limits

Section 5.2 describes variance selection, log-transformed expression and distance-derived affinities, but leaves numerical details incomplete.[2] The original eleven historical expression files and complete identity mappings have subsequently been recovered and checked against the official GDC retirement manifest. Top-3000 raw-variance selection followed by `log2(x+1e-16)` and centered **negative distances** reproduces all 55 affinities to about 1e-4. Log base and offset are empirically supported, not recovered author code. The original Figure 3 stochastic settings remain unresolved.

Manuscript Figures 2 and 3 reproduce Greenberg et al.’s Figures 4 and 5, respectively. Both recompute all 55 pairwise affinities from verified historical expression files, and Figure 3 uses those affinities for exact inference. Manuscript Figure 1A uses the same expression files for its method comparison. Published vector coordinates and rounded annotations are verification targets only. The digitized reference data are retained, but the redraw and other unselected plots are no longer generated. Perturb-and-MAP remains available in the library.

The two heatmaps use the original paper’s layout, axis labels, and highlights. They reproduce every printed cell label to one decimal place, including the mirrored `-0.0` labels for 6a88/0232 in the original Figure 5. The PDF coordinates are finite-precision references, not full-precision author data; the plots are not claimed to be pixel-identical.

## Provenance

`resources/paper/source_audit.json` records two byte-identical official supplemental downloads, their sizes, ZIP/PDF SHA-256 values and retrieved URLs. `resources/paper/extraction_provenance.json` records the supplied main PDF checksum and vector-coordinate calibration. Verification receipts accompany the TCGA figures. `config/figures.yaml` declares the four retained figure assets. Historical reports retain their original experiment scope and must not override the current source recovery status.

## Sources

[1] https://papers.nips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Supplemental.zip — Official 2018 supplementary appendix
[2] https://proceedings.neurips.cc/paper_files/paper/2018/file/29c4a0e4ef7d1969a94a5f4aadd20690-Paper.pdf — Greenberg et al., NeurIPS 2018
