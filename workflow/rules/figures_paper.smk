# Selected paper figures only; include from the parent workflow.
# Each rule writes exactly one PNG, its SVG, and structured verification.
PAPER_EXPRESSION_INPUTS = [
    *ORIGINAL_BRCA_RAW,
    ORIGINAL_BRCA_MANIFEST,
    ORIGINAL_BRCA_MAPPING,
    "config/original_brca.yaml",
    "reproduction/src/clustering_reproduction/original_brca.py",
    "src/greenberg_clustering/paper_model.py",
]


rule figure_1:
    input:
        expression=PAPER_EXPRESSION_INPUTS,
        config="config/paper.yaml",
        provenance="resources/paper/extraction_provenance.json",
        library="reproduction/src/clustering_reproduction/figures/paper.py",
        script="scripts/figures/figure_1.py",
        source="resources/paper/published_figures.json",
        scores="resources/paper/figure2_scores.csv",
        specification="resources/paper/source_audit.json",
        core="src/greenberg_clustering/core.py",
    output:
        png="results/paper/figure_1.png",
        svg="results/paper/figure_1.svg",
        verification="results/paper/figure_1.verification.json",
    log:
        "logs/figures/figure_1.log"
    threads: 1
    resources:
        mem_mb=1024
    shell:
        "python scripts/figures/figure_1.py --project-root . --output {output.png:q} > {log:q} 2>&1"


rule figure_2:
    input:
        config="config/paper.yaml",
        provenance="resources/paper/extraction_provenance.json",
        library="reproduction/src/clustering_reproduction/figures/paper.py",
        script="scripts/figures/figure_2.py",
        reference="resources/paper/figure3_reference.csv",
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
        "python scripts/figures/figure_2.py --project-root . --output {output.png:q} > {log:q} 2>&1"


rule figure_3:
    input:
        expression=PAPER_EXPRESSION_INPUTS,
        config="config/paper.yaml",
        provenance="resources/paper/extraction_provenance.json",
        library="reproduction/src/clustering_reproduction/figures/paper.py",
        script="scripts/figures/figure_3.py",
        source="resources/paper/published_figures.json",
        scores="resources/paper/figure2_scores.csv",
        specification="resources/paper/source_audit.json",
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
        "python scripts/figures/figure_3.py --project-root . --output {output.png:q} > {log:q} 2>&1"


rule figure_4:
    input:
        expression=PAPER_EXPRESSION_INPUTS,
        config="config/paper.yaml",
        provenance="resources/paper/extraction_provenance.json",
        library="reproduction/src/clustering_reproduction/figures/paper.py",
        script="scripts/figures/figure_4.py",
        source="resources/paper/published_figures.json",
        scores="resources/paper/figure2_scores.csv",
        specification="resources/paper/source_audit.json",
        core="src/greenberg_clustering/core.py",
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
        "python scripts/figures/figure_4.py --project-root . --output {output.png:q} > {log:q} 2>&1"
