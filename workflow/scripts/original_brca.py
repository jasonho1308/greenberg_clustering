"""Thin adapter for the recovered original BRCA library experiment."""
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

log_path = Path(snakemake.log[0])
log_path.parent.mkdir(parents=True, exist_ok=True)
with log_path.open("w") as log, redirect_stdout(log), redirect_stderr(log):
    from clustering_reproduction.original_brca import run

    run(Path.cwd(), Path(snakemake.output.report).parent)
