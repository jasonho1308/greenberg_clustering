"""Independent numerical contracts; synthetic fixtures are not clinical truth."""
import json
import math
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
import yaml

from greenberg_clustering.paper_model import preprocess_expression


@pytest.fixture(autouse=True)
def single_threaded_numerics():
    with threadpool_limits(limits=1):
        yield


def distances_oracle(features):
    """Deliberately avoid the production pdist/squareform implementation."""
    return np.array([[math.sqrt(sum((float(a) - float(b)) ** 2
                                   for a, b in zip(left, right)))
                      for right in features] for left in features])


def scores_oracle(features):
    distances = distances_oracle(features)
    upper = [distances[i, j] for i in range(len(features))
             for j in range(i + 1, len(features))]
    scores = sum(upper) / len(upper) - distances
    np.fill_diagonal(scores, 0)
    return scores


def graph_oracle(features, neighbors):
    distances = distances_oracle(features)
    adjacency = np.zeros((len(features), len(features)), dtype=int)
    for i in range(len(features)):
        # Stable row-index ties, with self excluded before sorting.
        nearest = sorted((j for j in range(len(features)) if j != i),
                         key=lambda j: (distances[i, j], j))[:neighbors]
        adjacency[i, nearest] = 1
    return np.maximum(adjacency, adjacency.T)


def synthetic_features(n):
    return np.array([[0., 0.], [0., 1.], [1., 0.],
                     [8., 8.], [8., 9.], [9., 8.],
                     [20., -5.], [21., -5.]])[:n]


def same_partition(left, right):
    left, right = np.asarray(left), np.asarray(right)
    np.testing.assert_array_equal(left[:, None] == left[None, :],
                                  right[:, None] == right[None, :])


def test_recovered_log2_formula_raw_variance_selection_and_stable_ties():
    expression = np.array([[0., 5., 0., 1000.],
                           [2., 5., 2., 1001.],
                           [4., 5., 4., 1008.]])
    original = expression.copy()
    means = [sum(row[j] for row in expression) / len(expression)
             for j in range(expression.shape[1])]
    variances = [sum((row[j] - means[j]) ** 2 for row in expression)
                 / len(expression) for j in range(expression.shape[1])]
    indices = sorted(range(expression.shape[1]), key=lambda j: (-variances[j], j))[:3]
    expected = np.array([[math.log2(float(row[j]) + 1e-16) for j in indices]
                         for row in expression])
    actual = preprocess_expression(expression, top_genes=3, epsilon=1e-16, log_base=2)
    np.testing.assert_array_equal(actual.selected_indices, [3, 0, 2])
    np.testing.assert_array_equal(actual.selected_indices, indices)
    np.testing.assert_allclose(actual.log_expression, expected, rtol=1e-14)
    np.testing.assert_allclose(actual.scores, scores_oracle(expected), atol=1e-12)
    np.testing.assert_array_equal(expression, original)
    assert actual.metadata['log_base'] == 2


def test_natural_log_default_is_unchanged():
    expression = np.array([[0., 1.], [2., 5.], [4., 9.]])
    default = preprocess_expression(expression, top_genes=2)
    explicit = preprocess_expression(expression, top_genes=2, log_base='e')
    expected = np.log(expression[:, [1, 0]] + 1e-8)
    np.testing.assert_array_equal(default.log_expression, explicit.log_expression)
    np.testing.assert_allclose(default.log_expression, expected)
    np.testing.assert_allclose(default.scores, scores_oracle(expected), atol=1e-12)
    assert default.metadata['log_base'] == 'e'


@pytest.mark.parametrize('base', [0.5, 2, 10, math.e])
def test_numeric_log_bases_follow_change_of_base(base):
    x = np.array([[0., 2.], [1., 4.], [3., 8.]])
    natural = preprocess_expression(x, epsilon=0.25)
    actual = preprocess_expression(x, epsilon=0.25, log_base=base)
    np.testing.assert_allclose(actual.log_expression, natural.log_expression / math.log(base))
    np.testing.assert_allclose(actual.scores, scores_oracle(actual.log_expression), atol=1e-12)


@pytest.mark.parametrize('base', [True, False, np.bool_(True), 0, -2, 1, 1.0,
                                np.nan, np.inf, -np.inf, None, '2', 'ln', [], 1j])
def test_invalid_log_bases_are_rejected(base):
    with pytest.raises(ValueError):
        preprocess_expression([[1., 2.], [3., 4.]], log_base=base)


@pytest.mark.parametrize('n', [6, 8])
def test_same_feature_baselines_match_independent_candidate_search(n):
    from clustering_reproduction.feature_baselines import feature_baselines

    features = synthetic_features(n)
    original = features.copy()
    actual = feature_baselines(features, graph_neighbors=3, seed=3353)
    repeated = feature_baselines(features, graph_neighbors=3, seed=3353)
    distances = distances_oracle(features)
    adjacency = graph_oracle(features, 3)
    np.testing.assert_array_equal(features, original)
    np.testing.assert_allclose(actual['distances'], distances)
    np.testing.assert_array_equal(actual['knn_adjacency'], adjacency)
    assert set(np.unique(adjacency)) <= {0, 1}
    assert not np.diag(adjacency).any()
    np.testing.assert_array_equal(adjacency, adjacency.T)
    assert np.all(adjacency.sum(axis=1) >= 3)
    assert actual['metadata']['graph_neighbors'] == 3
    assert actual['metadata']['seed'] == 3353
    assert set(actual['methods']) == {'kmeans', 'knn_graph_spectral'}

    for method in ('kmeans', 'knn_graph_spectral'):
        independent = []
        for k in range(2, n):
            if method == 'kmeans':
                labels = KMeans(n_clusters=k, n_init=50, random_state=3353).fit_predict(features)
            else:
                labels = SpectralClustering(n_clusters=k, affinity='precomputed',
                                           n_init=30, eigen_solver='arpack',
                                           random_state=3353).fit_predict(adjacency)
            if 1 < len(np.unique(labels)) < n:
                independent.append((float(silhouette_score(distances, labels, metric='precomputed')), k, labels))
        best = sorted(independent, key=lambda item: (-item[0], item[1]))[0]
        result = actual['methods'][method]
        assert result['k'] == best[1]
        assert result['silhouette'] == pytest.approx(best[0], abs=1e-12)
        same_partition(result['labels'], best[2])
        np.testing.assert_array_equal(result['labels'], repeated['methods'][method]['labels'])
        assert result['silhouette'] == repeated['methods'][method]['silhouette']
        assert np.asarray(result['labels']).dtype.kind in 'iu'
        valid_candidates = [item for item in result['candidates']
                            if item.get('silhouette') is not None and item.get('labels') is not None]
        assert {item['k'] for item in valid_candidates} == {item[1] for item in independent}
        for candidate in valid_candidates:
            assert len(candidate['labels']) == n
            measured = silhouette_score(distances, candidate['labels'], metric='precomputed')
            assert candidate['silhouette'] == pytest.approx(measured, abs=1e-12)
        assert result['silhouette'] == pytest.approx(max(c['silhouette'] for c in valid_candidates))


def test_neighbor_distance_ties_prefer_original_row_order():
    from clustering_reproduction.feature_baselines import feature_baselines

    features = np.array([[0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.], [9., 9.]])
    result = feature_baselines(features, graph_neighbors=1, seed=3353)
    np.testing.assert_array_equal(result['knn_adjacency'], graph_oracle(features, 1))
    assert result['metadata']['graph_components'] >= 1


@pytest.mark.parametrize('features', [[], [1., 2.], [[1.], [2.]], np.empty((3, 0)),
                                    [[1.], [np.nan], [2.]], [[1.], [np.inf], [2.]],
                                    np.zeros((6, 2))])
def test_invalid_or_degenerate_features_are_rejected(features):
    from clustering_reproduction.feature_baselines import feature_baselines

    with pytest.raises(ValueError):
        feature_baselines(features, graph_neighbors=1)


@pytest.mark.parametrize('kwargs', [{'graph_neighbors': value} for value in [True, 0, -1, 6, 1.5]]
                         + [{'seed': value} for value in [True, -1, 2.5, None]])
def test_invalid_baseline_parameters_are_rejected(kwargs):
    from clustering_reproduction.feature_baselines import feature_baselines

    with pytest.raises(ValueError):
        feature_baselines(synthetic_features(6), **kwargs)


def test_compare_exports_same_features_unsupervised_labels_and_graph(tmp_path):
    from clustering_reproduction.full_inference_comparison import compare

    features = synthetic_features(6)
    result = compare(scores_oracle(features), np.array(list('ABCDEF')), tmp_path,
                     'SYNTHETIC CONTRACT TEST', {'kind': 'synthetic; no verified subtype labels'},
                     features=features, graph_neighbors=3, baseline_seed=3353)
    assert result['ground_truth_subtypes_available'] is False
    methods = result['feature_baselines']['methods']
    assignments = pd.read_csv(tmp_path / 'assignments.csv')
    for method in ('kmeans', 'knn_graph_spectral'):
        assert method in assignments.columns
        same_partition(assignments[method], methods[method]['labels'])
    with np.load(tmp_path / 'inference_arrays.npz', allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays['expression_features'], features)
        np.testing.assert_array_equal(arrays['knn_adjacency'], graph_oracle(features, 3))
    saved = json.loads((tmp_path / 'metrics.json').read_text())
    assert set(saved['feature_baselines']['methods']) == {'kmeans', 'knn_graph_spectral'}


@pytest.mark.parametrize('bad_features', [synthetic_features(6)[:-1], synthetic_features(6) * 2])
def test_compare_rejects_mismatched_feature_rows_or_scores(tmp_path, bad_features):
    from clustering_reproduction.full_inference_comparison import compare

    with pytest.raises(ValueError):
        compare(scores_oracle(synthetic_features(6)), np.array(list('ABCDEF')), tmp_path,
                'SYNTHETIC INVALID INPUT', {'kind': 'synthetic'}, features=bad_features)


def test_equal_silhouettes_choose_smaller_k(monkeypatch):
    import importlib
    module = importlib.import_module('clustering_reproduction.feature_baselines')
    monkeypatch.setattr(module, 'silhouette_score', lambda *args, **kwargs: 0.25)
    result = module.feature_baselines(synthetic_features(6), graph_neighbors=3)
    assert all(method['k'] == 2 for method in result['methods'].values())


def test_disconnected_graph_is_valid_and_warnings_are_saved():
    from clustering_reproduction.feature_baselines import feature_baselines

    result = feature_baselines(synthetic_features(6), graph_neighbors=1)
    assert result['metadata']['graph_components'] == 2
    candidates = result['methods']['knn_graph_spectral']['candidates']
    assert any('not fully connected' in warning
               for candidate in candidates for warning in candidate['warnings'])


def test_original_brca_script_delegates_with_captured_logs(tmp_path, monkeypatch):
    import runpy
    import sys
    from types import ModuleType, SimpleNamespace

    calls = []
    module = ModuleType('clustering_reproduction.original_brca')

    def run(project, output_dir):
        calls.append((project, output_dir))
        print('library stdout')
        print('library stderr', file=sys.stderr)

    module.run = run
    monkeypatch.setitem(sys.modules, module.__name__, module)
    project = Path(__file__).resolve().parents[1]
    log = tmp_path / 'logs/run.log'
    report = tmp_path / 'results/report.md'
    runpy.run_path(str(project / 'workflow/scripts/original_brca.py'),
                   init_globals={'snakemake': SimpleNamespace(
                       log=[str(log)], output=SimpleNamespace(report=str(report)))})
    assert calls == [(Path.cwd(), report.parent)]
    assert log.read_text().splitlines() == ['library stdout', 'library stderr']


def test_original_brca_configuration_and_pixi_tasks():
    project = Path(__file__).resolve().parents[1]
    configuration = yaml.safe_load((project / 'config/original_brca.yaml').read_text())
    assert configuration == {'top_genes': 3000, 'epsilon': 1e-16, 'log_base': 2,
                             'graph_neighbors': 3, 'baseline_seed': 3353}
    tasks = tomllib.loads((project / 'pixi.toml').read_text())['tasks']
    assert tasks['figure-5'] == 'snakemake --cores 1 --scheduler greedy --rerun-incomplete figure_5'
    assert tasks['reproduce-dry-run'].endswith('--dry-run')
    assert not tasks['reproduce'].endswith(' paper_all')
    assert 'subtypes' not in tasks and 'trees' not in tasks
