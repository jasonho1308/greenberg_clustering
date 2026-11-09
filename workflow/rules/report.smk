rule report:
    input:
        metrics=expand("results/tcga/{dataset}/{setting}/metrics.json", dataset=DATASETS, setting=SETTINGS),
        plots=expand("results/tcga/{dataset}/{setting}/uncertainty.png", dataset=DATASETS, setting=SETTINGS),
        scatters=expand("results/tcga/{dataset}/{setting}/approximation_scatter.png", dataset=DATASETS, setting=SETTINGS),
        diagnostics=expand("results/tcga/prepared/{dataset}/{setting}.json", dataset=DATASETS, setting=SETTINGS),
        manifest=metadata_path,
        config=RESOLVED,
        sources="docs/tcga-sources.json",
        source_block="workflow/report/sources.md"
    output:
        markdown="results/tcga/report.md",
        html="results/tcga/report.html",
        table="results/tcga/evaluation.csv",
        figure="results/tcga/evaluation_summary.png",
        checks="results/tcga/report_checks.json"
    log:
        "logs/tcga/report.log"
    resources:
        mem_mb=1024
    script:
        "../scripts/report.py"
