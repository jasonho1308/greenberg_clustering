"""Greenberg et al. (NeurIPS 2018) flat-clustering uncertainty.

Independent implementation; not the paper authors' official software.
The core library depends only on NumPy/SciPy, never on Snakemake or TCGA.
"""
from .core import (
    ClusterTrellis,
    MAPResult,
    TreeTrellis,
    bitmask,
    correlation_log_energies,
    indices,
)

from .paper_model import fit_paper, preprocess_expression, perturb_and_map

__version__ = "0.3.0"
__all__ = ["ClusterTrellis", "MAPResult", "TreeTrellis", "bitmask",
           "correlation_log_energies", "indices", "fit_paper", "preprocess_expression",
           "perturb_and_map", "__version__"]
