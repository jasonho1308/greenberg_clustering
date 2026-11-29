# BRCA paper figures; include from the parent workflow.
BRCA_PAPER_INPUTS = [
    *ORIGINAL_BRCA_RAW,
    ORIGINAL_BRCA_MANIFEST,
    ORIGINAL_BRCA_MAPPING,
    "config/original_brca.yaml",
    "config/paper.yaml",
    "reproduction/src/clustering_reproduction/original_brca.py",
    "reproduction/src/clustering_reproduction/figures/paper.py",
    "src/greenberg_clustering/paper_model.py",
]


rule figure_2:
    input:
        sources=BRCA_PAPER_INPUTS,
        script="workflow/scripts/figure_2.py",
    output:
        png="results/paper/figure_2.png",
        svg="results/paper/figure_2.svg",
        verification="results/paper/figure_2.verification.json",
    log:
        "logs/figures/figure_2.log"
    threads: 1
    resources:
        mem_mb=1024
    shell:
        "python {input.script:q} --project-root . --output {output.png:q} > {log:q} 2>&1"


rule figure_3:
    input:
        sources=BRCA_PAPER_INPUTS,
        core="src/greenberg_clustering/core.py",
        script="workflow/scripts/figure_3.py",
    output:
        png="results/paper/figure_3.png",
        svg="results/paper/figure_3.svg",
        verification="results/paper/figure_3.verification.json",
    log:
        "logs/figures/figure_3.log"
    threads: 1
    resources:
        mem_mb=1024
    shell:
        "python {input.script:q} --project-root . --output {output.png:q} > {log:q} 2>&1"


rule figure_4:
    input:
        sources=BRCA_PAPER_INPUTS,
        core="src/greenberg_clustering/core.py",
        script="workflow/scripts/figure_4.py",
    output:
        png="results/paper/figure_4.png",
        svg="results/paper/figure_4.svg",
        verification="results/paper/figure_4.verification.json",
    log:
        "logs/figures/figure_4.log"
    threads: 1
    resources:
        mem_mb=1024
    shell:
        "python {input.script:q} --project-root . --output {output.png:q} > {log:q} 2>&1"


rule figure_5:
    input:
        sources=BRCA_PAPER_INPUTS,
        inference=["src/greenberg_clustering/core.py", "src/greenberg_clustering/partition_utils.py"],
        script="workflow/scripts/figure_5.py",
    output:
        png="results/paper/figure_5.png",
        svg="results/paper/figure_5.svg",
        verification="results/paper/figure_5.verification.json",
    log:
        "logs/figures/figure_5.log"
    threads: 1
    resources:
        mem_mb=512
    shell:
        "python {input.script:q} --project-root . --output {output.png:q} > {log:q} 2>&1"
