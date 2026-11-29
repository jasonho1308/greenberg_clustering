"""Figure 1B: frozen preparation -> fresh numerical inference -> one figure.

All paths are project-root relative. Include from workflow/Snakefile; this file
also runs standalone with --snakefile workflow/rules/figures_matched18.smk.
"""
MATCHED18_DESIGN = [
    "resources/selected/matched18/" + name for name in (
        "analysis_plan.json", "selection_criteria_before_fitting.json",
        "selected_patient_metadata.csv", "matched_pairs.csv",
        "mercaptopurine_all_available.csv", "provenance.json",
        "reference_metrics.json", "reference_assignments.csv",
        "reference_plot_verification.json",
    )
]
MATCHED18_NUMERICAL_OUTPUTS = [
    "results/selected/matched18/" + name for name in (
        "model_inputs.npz", "full_DP_checkpoint.npz", "inference_arrays.npz",
        "assignments.csv", "assignments_with_metadata_and_response.csv", "methods.csv",
        "baseline_candidates.json", "HCA_candidates.json", "metrics.json",
        "inference_verification.json", "average_leaf_annotations.csv",
    )
]
MATCHED18_NUMERICAL_LIBRARY = [
    "reproduction/src/clustering_reproduction/experiments/matched18.py",
    "src/greenberg_clustering/core.py",
    "src/greenberg_clustering/large.py",
    "reproduction/src/clustering_reproduction/evaluation.py",
    "reproduction/src/clustering_reproduction/feature_baselines.py",
    "reproduction/src/clustering_reproduction/full_inference_comparison.py",
    "reproduction/src/clustering_reproduction/tree_visualization.py",
]


rule prepare_matched18:
    input:
        expression="resources/subtypes/etv6_runx1_signature/prepared.npz",
        metadata="resources/subtypes/etv6_runx1_signature/sample_metadata.csv",
        design=MATCHED18_DESIGN,
        library="reproduction/src/clustering_reproduction/experiments/matched18.py",
        adapter="scripts/figures/prepare_matched18.py"
    output:
        prepared="results/selected/matched18/prepared.npz",
        validation="results/selected/matched18/selection_validation.json"
    log:
        "logs/selected/matched18/prepare.log"
    threads: 1
    resources:
        mem_mb=512
    shell:
        "python {input.adapter:q} --project-root . --stage prepare > {log:q} 2>&1"


rule infer_matched18:
    input:
        prepared="results/selected/matched18/prepared.npz",
        validation="results/selected/matched18/selection_validation.json",
        expression="resources/subtypes/etv6_runx1_signature/prepared.npz",
        metadata="resources/subtypes/etv6_runx1_signature/sample_metadata.csv",
        design=MATCHED18_DESIGN,
        library=MATCHED18_NUMERICAL_LIBRARY,
        adapter="scripts/figures/prepare_matched18.py"
    output:
        MATCHED18_NUMERICAL_OUTPUTS
    log:
        "logs/selected/matched18/inference.log"
    threads: 1
    resources:
        mem_mb=2048
    shell:
        "python {input.adapter:q} --project-root . --stage inference > {log:q} 2>&1"


rule figure_1b:
    input:
        numerical=MATCHED18_NUMERICAL_OUTPUTS,
        renderer="reproduction/src/clustering_reproduction/figures/matched18.py",
        helpers=["reproduction/src/clustering_reproduction/full_inference_comparison.py", "reproduction/src/clustering_reproduction/tree_visualization.py", "src/greenberg_clustering/large.py", "reproduction/src/clustering_reproduction/evaluation.py", "src/greenberg_clustering/core.py"],
        adapter="scripts/figures/figure_1b.py"
    output:
        png="results/paper/figure_1b.png",
        svg="results/paper/figure_1b.svg",
        pdf="results/paper/figure_1b.pdf"
    log:
        "logs/selected/matched18/figure_1b.log"
    threads: 1
    resources:
        mem_mb=512
    shell:
        "python {input.adapter:q} --project-root . --output {output.png:q} > {log:q} 2>&1"
