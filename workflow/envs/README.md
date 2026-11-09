# Software environment

This workflow runs inside the project-wide **Pixi** environment (`pixi.toml`, `pixi.lock`), including the editable `greenberg-clustering` library. Use `pixi install --locked` and `pixi run tcga`.

Per-rule Conda environments are intentionally not duplicated here: a second environment definition could diverge from the tested Pixi lock and would need a separate library installation. Do not pass `--use-conda` expecting it to change these rules. Consequently, `snakemake --lint` emits its environment/container advisory for these rules and exits nonzero; this is documented, not represented as a passing lint run. Its captured output is `results/verification/snakemake_lint.txt`.

The independent library's mandatory runtime dependencies are only NumPy and SciPy. The library's evaluation module uses the optional `evaluation` dependencies. Snakemake, HTTP downloads and cohort preparation remain outside the core library.
