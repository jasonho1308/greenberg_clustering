"""Validated geometry shared by the selected hierarchy figures.

Plotting is implemented only in the explicit ``figures`` modules.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def hierarchy_geometry(scores,method):
    """Reproduce build_hierarchy's exact dissimilarity, linkage and child order."""
    if method not in ('average','complete'):
        raise ValueError('only benchmark average/complete hierarchies are supported')
    matrix=np.asarray(scores,dtype=float)
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or len(matrix)<2:
        raise ValueError('at least two observations in a square score matrix required')
    if not np.isfinite(matrix).all() or not np.allclose(matrix,matrix.T,atol=1e-12,rtol=1e-12) or not np.allclose(np.diag(matrix),0,atol=1e-12):
        raise ValueError('finite symmetric zero-diagonal scores required')
    matrix=matrix/2+matrix.T/2
    distances=matrix.max()-matrix
    np.fill_diagonal(distances,0)
    return linkage(squareform(distances,checks=False),method=method)
