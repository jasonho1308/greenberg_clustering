rule preprocess:
    input:
        expression="results/tcga/assembled/{dataset}.npz",
        assembly="results/tcga/assembled/{dataset}.json",
        config=RESOLVED
    output:
        prepared="results/tcga/prepared/{dataset}/{setting}.npz",
        diagnostics="results/tcga/prepared/{dataset}/{setting}.json"
    params:
        stage="preprocess"
    log:
        "logs/tcga/preprocess/{dataset}/{setting}.log"
    benchmark:
        "results/tcga/benchmarks/preprocess/{dataset}/{setting}.tsv"
    resources:
        mem_mb=1024
    script:
        "../scripts/tcga_data.py"
