# Selected ETV6 figures: workbook -> source data -> average-only inference -> PNG.
# Run Snakemake in the project's Pixi environment, from the project root.
ETV6_SOURCE = "resources/selected/etv6/41467_2025_56229_MOESM6_ESM.xlsx"
ETV6_DATA = [
    "results/selected/etv6/data/" + name for name in (
        "published_UMAP_all194.csv", "mercaptopurine_all_available.csv",
        "MRD_source_headers_preserved.csv", "source_verification.json",
        "prepared.npz", "sample_metadata.csv", "cohort.json",
    )
]
ETV6_INFERENCE = [
    "results/selected/etv6/inference/" + name for name in (
        "assignments.csv", "inference_arrays.npz", "baseline_candidates.json",
        "HCA_candidates.json", "methods.csv", "assignments_with_mercaptopurine.csv",
        "average_leaf_annotations.csv", "verification.json",
    )
]


rule prepare_etv6_data:
    input:
        workbook=ETV6_SOURCE,
        provenance="resources/selected/etv6/provenance.json",
        script="scripts/figures/prepare_etv6.py",
        library="reproduction/src/clustering_reproduction/experiments/etv6.py"
    output:
        ETV6_DATA
    log:
        "logs/figures/prepare_etv6_data.log"
    threads: 1
    shell:
        "python scripts/figures/prepare_etv6.py --project-root . --stage data > {log:q} 2>&1"


rule prepare_etv6_inference:
    input:
        data=ETV6_DATA,
        script="scripts/figures/prepare_etv6.py",
        library=[
            "reproduction/src/clustering_reproduction/experiments/etv6.py",
            "reproduction/src/clustering_reproduction/feature_baselines.py",
            "reproduction/src/clustering_reproduction/evaluation.py",
            "src/greenberg_clustering/large.py",
            "reproduction/src/clustering_reproduction/tree_visualization.py",
            "reproduction/src/clustering_reproduction/full_inference_comparison.py",
        ]
    output:
        ETV6_INFERENCE
    log:
        "logs/figures/prepare_etv6_inference.log"
    threads: 1
    resources:
        mem_mb=1024
    shell:
        "python scripts/figures/prepare_etv6.py --project-root . --stage inference > {log:q} 2>&1"


rule figure_6:
    input:
        data=ETV6_DATA,
        script="scripts/figures/figure_6.py",
        library="reproduction/src/clustering_reproduction/figures/etv6.py"
    output:
        png="results/paper/figure_6.png",
        svg="results/paper/figure_6.svg",
        pdf="results/paper/figure_6.pdf"
    log:
        "logs/figures/figure_6.log"
    threads: 1
    shell:
        "python scripts/figures/figure_6.py --project-root . --output {output.png:q} > {log:q} 2>&1"


rule figure_7:
    input:
        inference=ETV6_INFERENCE,
        script="scripts/figures/figure_7.py",
        library="reproduction/src/clustering_reproduction/figures/etv6.py",
        helpers=[
            "src/greenberg_clustering/large.py",
            "reproduction/src/clustering_reproduction/full_inference_comparison.py",
        ]
    output:
        png="results/paper/figure_7.png",
        svg="results/paper/figure_7.svg",
        pdf="results/paper/figure_7.pdf"
    log:
        "logs/figures/figure_7.log"
    threads: 1
    shell:
        "python scripts/figures/figure_7.py --project-root . --output {output.png:q} > {log:q} 2>&1"
