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

__version__ = "0.1.0"
__all__ = ["ClusterTrellis", "MAPResult", "TreeTrellis", "bitmask",
           "correlation_log_energies", "indices", "__version__"]
