"""Thin adapter: Snakemake supplies paths; greenberg_clustering does inference."""
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import os
import traceback

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = str(snakemake.threads)

from clustering_reproduction.evaluation import main

args = ["--prepared", str(snakemake.input.prepared), "--config", str(snakemake.input.config),
        "--dataset", str(snakemake.wildcards.dataset), "--setting", str(snakemake.wildcards.setting),
        "--output-dir", str(snakemake.params.out_dir)]
with Path(snakemake.log[0]).open("w") as log, redirect_stdout(log), redirect_stderr(log):
    try:
        main(args)
    except Exception:
        traceback.print_exc()
        raise
