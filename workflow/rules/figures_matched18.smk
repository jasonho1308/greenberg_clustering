"""Figure 1B: published workbook -> matching -> fresh inference -> figure."""
ETV6_WORKBOOK = "resources/ball/41467_2025_56229_MOESM6_ESM.xlsx"
ETV6_SOURCE = "results/selected/etv6/source"
ETV6_SOURCE_SCRIPT = "workflow/scripts/prepare_etv6_source.py"
MATCHED18_DESIGN = "resources/ball/matched_pairs.json"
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


rule download_etv6_workbook:
    input:
        script=ETV6_SOURCE_SCRIPT,
    output:
        workbook=ETV6_WORKBOOK,
    shell:
        "python {input.script:q} download {output.workbook:q}"


rule extract_etv6_inputs:
    input:
        workbook=rules.download_etv6_workbook.output.workbook,
        script=ETV6_SOURCE_SCRIPT,
    output:
        expression=f"{ETV6_SOURCE}/prepared.npz",
        metadata=f"{ETV6_SOURCE}/sample_metadata.csv",
        response=f"{ETV6_SOURCE}/mercaptopurine_all_available.csv",
    shell:
        "python {input.script:q} extract {input.workbook:q} "
        "{output.expression:q} {output.metadata:q} {output.response:q}"


rule prepare_matched18:
    input:
        source=rules.extract_etv6_inputs.output,
        design=MATCHED18_DESIGN,
        library="reproduction/src/clustering_reproduction/experiments/matched18.py",
        adapter="workflow/scripts/prepare_matched18.py"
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
        source=rules.extract_etv6_inputs.output,
        design=MATCHED18_DESIGN,
        library=MATCHED18_NUMERICAL_LIBRARY,
        adapter="workflow/scripts/prepare_matched18.py"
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
        adapter="workflow/scripts/figure_1b.py"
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
