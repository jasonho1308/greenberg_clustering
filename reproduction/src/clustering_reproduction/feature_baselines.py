"""Label-blind feature baselines; kNN-graph spectral is NOT a classifier.

All K choices use the same feature-space Euclidean silhouette, never MAP labels.
"""
from __future__ import annotations

from numbers import Integral
import warnings

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits


def feature_baselines(features, *, graph_neighbors=3, seed=3353):
    """Compare K-means and spectral clustering on a binary union kNN graph.

    Exclude self-neighbors; equal distances prefer original input-row order.
    Use K=2..n-1, retaining the smaller K on equal silhouette. The graph degree
    can exceed graph_neighbors because an undirected union is used. Preserve
    graph-disconnection/solver warnings in the candidate records. Cluster IDs
    are arbitrary, and no supervised labels or clinical accuracy are involved.
    """
    x = np.asarray(features, dtype=float)
    if x.ndim != 2 or len(x) < 3 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise ValueError('features must be finite samples x features with at least 3 samples')
    n = len(x)
    if isinstance(graph_neighbors, (bool, np.bool_)) or not isinstance(graph_neighbors, Integral) or not 1 <= graph_neighbors < n:
        raise ValueError('graph_neighbors must be a positive integer smaller than the sample count')
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    seed, graph_neighbors = int(seed), int(graph_neighbors)
    distances = squareform(pdist(x, metric='euclidean'))
    if not np.isfinite(distances).all():
        raise ValueError('feature distances overflowed')
    ranked = distances.copy()
    np.fill_diagonal(ranked, np.inf)
    neighbors = np.argsort(ranked, axis=1, kind='stable')[:, :graph_neighbors]
    directed = np.zeros((n, n), dtype=np.uint8)
    directed[np.arange(n)[:, None], neighbors] = 1
    adjacency = np.maximum(directed, directed.T)
    np.fill_diagonal(adjacency, 0)
    n_components = int(connected_components(adjacency, directed=False, return_labels=False))
    output = {'distances': distances, 'knn_adjacency': adjacency, 'methods': {},
              'metadata': {'graph_neighbors': graph_neighbors, 'graph_components': n_components,
                           'graph_rule': 'binary undirected union, diagonal zero, no self-neighbors',
                           'neighbor_tie_rule': 'original sample-row order',
                           'seed': seed, 'candidate_k': list(range(2, n)),
                           'K_selection': 'maximum Euclidean silhouette on identical expression features; smaller K breaks ties',
                           'selection_geometry': 'Euclidean on supplied features',
                           'no_supervised_training': True, 'subtype_accuracy_available': False,
                           'kmeans_n_init': 50, 'spectral_n_init': 30}}
    with threadpool_limits(limits=1):
        for name in ('kmeans', 'knn_graph_spectral'):
            candidates = []
            best = None
            for k in range(2, n):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    if name == 'kmeans':
                        estimator = KMeans(n_clusters=k, n_init=50, random_state=seed, algorithm='lloyd')
                        labels = estimator.fit_predict(x)
                    else:
                        estimator = SpectralClustering(n_clusters=k, affinity='precomputed',
                                                       eigen_solver='arpack', random_state=seed,
                                                       n_init=30, assign_labels='kmeans')
                        labels = estimator.fit_predict(adjacency.astype(float))
                record = {'k': k, 'actual_k': int(len(np.unique(labels))),
                          'labels': labels.astype(int).tolist(),
                          'warnings': sorted(set(str(w.message) for w in caught))}
                if name == 'kmeans':
                    record['inertia'] = float(estimator.inertia_)
                if record['actual_k'] != k:
                    record.update(status='skipped: degenerate partition', silhouette=None)
                    candidates.append(record)
                    continue
                score = float(silhouette_score(distances, labels, metric='precomputed'))
                record.update(status='evaluated', silhouette=score)
                candidates.append(record)
                if best is None or score > best['silhouette']:
                    best = record
            if best is None:
                raise ValueError(f'no nondegenerate silhouette candidate for {name}')
            output['methods'][name] = {'labels': np.asarray(best['labels'], dtype=int),
                                      'k': best['k'], 'silhouette': best['silhouette'],
                                      'candidates': candidates}
    return output
