# This rule calls the installed library; no paper algorithms live in workflow/.
rule evaluate:
    input:
        prepared="results/tcga/prepared/{dataset}/{setting}.npz",
        diagnostics="results/tcga/prepared/{dataset}/{setting}.json",
        config=RESOLVED,
        core="src/greenberg_clustering/core.py",
        supports="src/greenberg_clustering/supports.py",
        evaluation="src/greenberg_clustering/evaluation.py"
    output:
        metrics="results/tcga/{dataset}/{setting}/metrics.json",
        assignments="results/tcga/{dataset}/{setting}/assignments.csv",
        comparison="results/tcga/{dataset}/{setting}/pairwise_comparison.csv",
        other_pairwise=expand("results/tcga/{{dataset}}/{{setting}}/pairwise_{method}.csv", method=[method for method in METHODS if method != "exact"]),
        methods="results/tcga/{dataset}/{setting}/method_metrics.csv",
        pairs="results/tcga/{dataset}/{setting}/pairwise_exact.csv",
        heatmap="results/tcga/{dataset}/{setting}/uncertainty.png",
        scatter="results/tcga/{dataset}/{setting}/approximation_scatter.png"
    params:
        out_dir=lambda wildcards, output: str(Path(output.metrics).parent)
    log:
        "logs/tcga/evaluate/{dataset}/{setting}.log"
    benchmark:
        "results/tcga/benchmarks/evaluate/{dataset}/{setting}.tsv"
    resources:
        mem_mb=1536
    script:
        "../scripts/evaluate.py"
