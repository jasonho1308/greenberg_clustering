"""Geometry contracts retained after removing unselected tree rendering."""
import numpy as np
import pytest
from scipy.cluster.hierarchy import dendrogram
from scipy.spatial.distance import squareform

from greenberg_clustering.large import fit_hierarchy
from clustering_reproduction.tree_visualization import hierarchy_geometry

SCORES = np.array([[0., 2., -1., -1.], [2., 0., -1., -1.],
                   [-1., -1., 0., 2.], [-1., -1., 2., 0.]])


@pytest.mark.parametrize('method', ['average', 'complete'])
def test_geometry_exactly_matches_numerical_hierarchy(method):
    model = fit_hierarchy(SCORES, method=method)
    linkage = hierarchy_geometry(SCORES, method)
    assert linkage.shape == (3, 4)
    masks = [1 << i for i in range(4)]
    for row in linkage:
        left, right = int(row[0]), int(row[1])
        mask = masks[left] | masks[right]
        assert model.children[mask] == (masks[left], masks[right])
        masks.append(mask)
    assert set(masks) == set(model.energies)
    assert sorted(dendrogram(linkage, no_plot=True)['leaves']) == list(range(4))
    expected_distances = SCORES.max() - SCORES
    np.fill_diagonal(expected_distances, 0)
    assert np.isfinite(squareform(expected_distances)).all()


def test_geometry_has_no_reference_label_argument_or_plotting_side_effects(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    first = hierarchy_geometry(SCORES, 'average')
    np.testing.assert_array_equal(first, hierarchy_geometry(SCORES.copy(), 'average'))
    with pytest.raises(TypeError):
        hierarchy_geometry(SCORES, 'average', labels=['A', 'A', 'B', 'B'])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('scores,method', [
    (np.zeros((1, 1)), 'average'),
    (SCORES, 'ward'),
    ([[0., 1.], [2., 0.]], 'average'),
    ([[1., 1.], [1., 0.]], 'average'),
    ([[0., np.inf], [np.inf, 0.]], 'average'),
])
def test_invalid_geometry_is_rejected(scores, method):
    with pytest.raises(ValueError):
        hierarchy_geometry(scores, method)
