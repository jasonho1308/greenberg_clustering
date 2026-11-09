checkpoint discover:
    input:
        config=RESOLVED
    output:
        cohorts="resources/tcga/metadata/cohorts.json",
        manifest="resources/tcga/metadata/manifest.tsv",
        api=directory("resources/tcga/metadata/api")
    params:
        stage="discover",
        out_dir=lambda wildcards, output: str(Path(output.cohorts).parent)
    log:
        "logs/tcga/discover.log"
    benchmark:
        "results/tcga/benchmarks/discover.tsv"
    resources:
        mem_mb=512
    retries: 2
    script:
        "../scripts/tcga_data.py"


rule download_expression:
    input:
        manifest=metadata_path
    output:
        table=ensure("resources/tcga/raw/{file_id}.tsv", non_empty=True),
        receipt=ensure("resources/tcga/receipts/{file_id}.json", non_empty=True)
    params:
        stage="download"
    log:
        "logs/tcga/download/{file_id}.log"
    benchmark:
        "results/tcga/benchmarks/download/{file_id}.tsv"
    resources:
        mem_mb=256
    retries: 2
    script:
        "../scripts/tcga_data.py"


rule assemble:
    input:
        manifest=metadata_path,
        raw=selected_raw_files,
        receipts=selected_receipts,
        config=RESOLVED
    output:
        expression="results/tcga/assembled/{dataset}.npz",
        diagnostics="results/tcga/assembled/{dataset}.json"
    params:
        stage="assemble",
        raw_dir=lambda wildcards, input: str(Path(input.raw[0]).parent)
    log:
        "logs/tcga/assemble/{dataset}.log"
    benchmark:
        "results/tcga/benchmarks/assemble/{dataset}.tsv"
    resources:
        mem_mb=1024
    script:
        "../scripts/tcga_data.py"


rule tcga_downloads:
    input:
        expand("results/tcga/assembled/{dataset}.npz", dataset=DATASETS),
        expand("results/tcga/assembled/{dataset}.json", dataset=DATASETS)
