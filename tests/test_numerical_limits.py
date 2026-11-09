"""Do not return NaN probabilities when even log weights overflow float64."""
import pytest

from greenberg_clustering import ClusterTrellis, TreeTrellis


def test_dense_log_weight_overflow_is_explicit():
    trellis = ClusterTrellis([0, 1e308, 1e308, 0])
    with pytest.raises(OverflowError, match="rescale energies"):
        trellis.fit()


def test_tree_log_weight_overflow_is_explicit():
    with pytest.raises(OverflowError, match="rescale energies"):
        TreeTrellis(2, {1: 1e308, 2: 1e308, 3: 0}, {3: (1, 2)})
