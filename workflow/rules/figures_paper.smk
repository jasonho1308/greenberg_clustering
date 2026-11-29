# Appendix heatmaps; include from the parent workflow.
PAPER_HEATMAP_INPUTS = [
    *ORIGINAL_BRCA_RAW,
    ORIGINAL_BRCA_MANIFEST,
    ORIGINAL_BRCA_MAPPING,
    "config/original_brca.yaml",
    "config/paper.yaml",
    "resources/paper/extraction_provenance.json",
    "resources/paper/published_figures.json",
    "resources/paper/figure2_scores.csv",
    "resources/paper/source_audit.json",
    "reproduction/src/clustering_reproduction/original_brca.py",
    "reproduction/src/clustering_reproduction/figures/paper.py",
    "src/greenberg_clustering/paper_model.py",
]


rule figure_2:
    input:
        sources=PAPER_HEATMAP_INPUTS,
        script="scripts/figures/figure_2.py",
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
        sources=PAPER_HEATMAP_INPUTS,
        core="src/greenberg_clustering/core.py",
        script="scripts/figures/figure_3.py",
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
