# Install `greenberg-clustering`

The library requires **Python 3.11 or newer**. Its only runtime dependencies are NumPy and SciPy, which `pip` installs automatically. The package name is `greenberg-clustering`; the Python import name is `greenberg_clustering`.

## Install from the repository

Open a terminal in the repository root (the directory with `README.md` and `pyproject.toml`). Using a virtual environment keeps this install separate from other projects:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows PowerShell, use `py -3 -m venv .venv` and `.\.venv\Scripts\Activate.ps1`, then run the same `python -m pip install .` command. Use `python --version` in the activated environment to check that it meets the minimum version.

Install from the repository **root**, not the `reproduction/` directory. Pixi, Snakemake, plotting packages, and the study datasets are not needed to use the library. If you are editing the library itself, use `python -m pip install -e .` instead so source changes take effect without reinstalling.

## Check your installation

```bash
python -c "from greenberg_clustering import fit_paper; print(fit_paper([[0, 2], [2, 0]]).map_clustering().clusters)"
```

Expected output: `((0, 1),)`. If the import fails, check that you are running the same Python interpreter you used to install the package. `python -m pip show greenberg-clustering` reports the installed version and location.

## Install a wheel in another project

To build a wheel, run these commands from the repository root in an active Python environment:

```bash
python -m pip install build
python -m build --wheel
```

Copy the resulting `greenberg_clustering-*.whl` from `dist/` to the other project. In that project's active environment, install the wheel using its exact filename (shown here for version 0.3.0):

```bash
python -m pip install ./greenberg_clustering-0.3.0-py3-none-any.whl
```

The wheel contains only the library. It can be used without a checkout of this repository.

Next: [Library API and examples](api.md). For figure generation, see the separate [reproduction guide](reproduction.md).
