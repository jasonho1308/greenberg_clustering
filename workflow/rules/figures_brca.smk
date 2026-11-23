"""5 only: verified historical expression -> numerical preparation -> figure."""
BRCA_5_CODE = [
    "src/greenberg_clustering/core.py",
    "src/greenberg_clustering/large.py",
    "reproduction/src/clustering_reproduction/evaluation.py",
    "reproduction/src/clustering_reproduction/feature_baselines.py",
    "reproduction/src/clustering_reproduction/original_brca.py",
    "src/greenberg_clustering/paper_model.py",
    "reproduction/src/clustering_reproduction/full_inference_comparison.py",
    "reproduction/src/clustering_reproduction/tree_visualization.py",
    "reproduction/src/clustering_reproduction/figures/brca.py",
]

rule prepare_brca_5:
    input:
        raw=ORIGINAL_BRCA_RAW,
        manifest=ORIGINAL_BRCA_MANIFEST,
        mapping=ORIGINAL_BRCA_MAPPING,
        subtypes=f"{ORIGINAL_BRCA_SOURCE}/subtypes/reference_labels_primary_2018.csv",
        script="scripts/figures/prepare_brca.py",
        code=BRCA_5_CODE,
    output:
        arrays="results/selected/brca11/arrays.npz",
        assignments="results/selected/brca11/assignments.csv",
        metrics="results/selected/brca11/metrics.json",
    log:
        "logs/figures/prepare_brca_5.log"
    shell:
        "python {input.script:q} --project-root . --output-dir results/selected/brca11 > {log:q} 2>&1"

rule figure_5:
    input:
        arrays=rules.prepare_brca_5.output.arrays,
        assignments=rules.prepare_brca_5.output.assignments,
        metrics=rules.prepare_brca_5.output.metrics,
        script="scripts/figures/figure_5.py",
        code=BRCA_5_CODE,
    output:
        png="results/paper/figure_5.png",
        svg="results/paper/figure_5.svg",
        pdf="results/paper/figure_5.pdf",
        data="results/paper/figure_5_data.csv",
        verification="results/paper/figure_5_verification.json",
    log:
        "logs/figures/figure_5.log"
    shell:
        "python {input.script:q} --project-root . --output {output.png:q} > {log:q} 2>&1"
