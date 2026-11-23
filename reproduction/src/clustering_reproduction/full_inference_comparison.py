"""Full exact small-cohort inference, honestly distinguished from display trees.

An exponential-size request is rejected BEFORE fitting/allocating energies.
Dendrograms are display scaffolds: the full MAP partition is computed first
without any hierarchy, and may contain clusters that are not tree nodes.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components
from scipy.special import logsumexp
from sklearn.metrics import adjusted_rand_score, silhouette_score
import yaml

from greenberg_clustering.core import ClusterTrellis, indices
from greenberg_clustering.partition_utils import partition_labels
from greenberg_clustering.large import fit_hierarchy
from greenberg_clustering.paper_model import preprocess_expression
from clustering_reproduction.tree_visualization import hierarchy_geometry


def feasibility(n,max_items=18):
    if isinstance(n,bool) or not isinstance(n,int) or n<0:
        raise ValueError('n must be a nonnegative integer')
    return {'n_samples':n,'exact_full_trellis_executed':False,
        'feasible_under_safety_limit':n<=max_items,'max_items':max_items,
        'subset_states':str(2**n),'one_float64_table_bytes':str(8*2**n),
        'one_float64_table_bytes_scientific':format(8*2**n,'.4e'),
        'time_complexity':'O(3**n)','three_power_n_scientific':format(3**n,'.4e'),
        'status':'ready' if n<=max_items else 'blocked: exact subset DP is computationally infeasible; not allocated'}


def fit_full(scores,max_items=18):
    n=len(scores)
    if not feasibility(n,max_items)['feasible_under_safety_limit']:
        raise ValueError('full exact inference rejected before exponential allocation')
    return ClusterTrellis.from_pairwise(scores,max_items=max_items).fit()


def restricted_log_pairs(model):
    """Log-sum exact-block events, never log of underflowed probabilities."""
    n=model.n_items; logs=np.zeros((n,n))
    for i in range(n):
        for j in range(i+1,n):
            pair=(1<<i)|(1<<j)
            values=[model.cluster_log_marginal(mask) for mask in model.energies if mask&pair==pair]
            logs[i,j]=logs[j,i]=min(0.,float(logsumexp(values)))
    return logs




def _palette(k):
    colors=list(plt.get_cmap('tab10').colors)
    if k>10: colors=list(plt.get_cmap('tab20').colors)
    return colors[:k] if k<=len(colors) else [plt.get_cmap('turbo')(i/(k-1)) for i in range(k)]


def aligned_display_labels(labels,reference):
    """Match colours for comparison ONLY; preserve raw assignments in CSV."""
    unique=np.unique(labels); targets=np.unique(reference)
    counts=np.array([[np.sum((labels==a)&(reference==b)) for b in targets] for a in unique])
    rows,cols=linear_sum_assignment(-counts)
    mapping={int(unique[i]):int(targets[j]) for i,j in zip(rows,cols)}
    next_label=int(targets.max())+1
    for value in unique:
        if int(value) not in mapping:
            mapping[int(value)]=next_label; next_label+=1
    return np.array([mapping[int(value)] for value in labels])






def compare(scores,ids,output_dir,title,provenance,*,features=None,graph_neighbors=3,baseline_seed=3353):
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    scores=np.asarray(scores,dtype=float); ids=np.asarray(ids,dtype=str); n=len(ids)
    if scores.shape!=(n,n) or not 2<=n<=12 or len(set(ids))!=n: raise ValueError('comparison requires 2..12 uniquely identified samples')
    baseline=None; extra_partitions={}; feature_array=None
    distances=scores.max()-scores; np.fill_diagonal(distances,0)
    selection_geometry='max(W)-W dissimilarity'
    if features is not None:
        from clustering_reproduction.feature_baselines import feature_baselines
        feature_array=np.asarray(features,dtype=float)
        if feature_array.ndim!=2 or len(feature_array)!=n: raise ValueError('features must align with score rows')
        baseline=feature_baselines(feature_array,graph_neighbors=graph_neighbors,seed=baseline_seed)
        distances=baseline['distances']
        expected=distances[np.triu_indices(n,1)].mean()-distances
        np.fill_diagonal(expected,0)
        if not np.allclose(scores,expected,atol=1e-8,rtol=1e-10):
            raise ValueError('features and scores do not share the same centered Euclidean geometry')
        selection_geometry='Euclidean on identical supplied expression features'
        extra_partitions={'K-means':baseline['methods']['kmeans']['labels'],
                          'kNN-graph spectral':baseline['methods']['knn_graph_spectral']['labels']}
    start=time.perf_counter(); full=fit_full(scores,max_items=18)
    logs=full.pairwise_log_marginals(); pairs=full.pairwise_marginals(); elapsed=time.perf_counter()-start
    full_labels=partition_labels(full.map_clustering().masks,n)
    assignments={'sample_id':ids,'full_exact_MAP':full_labels}
    result={'title':title,'provenance':provenance,'n_samples':n,'full_exact_executed':True,
        'ground_truth_subtypes_available':False,'subtype_accuracy_not_computable':True,
        'full':{'log_partition':full.log_partition,'MAP_log_energy':full.map_clustering().log_energy,
                'MAP_probability':float(np.exp(full.map_clustering().log_probability)),
                'MAP_clusters':[[str(ids[i]) for i in block] for block in full.map_clustering().clusters],
                'expected_clusters':float(sum(full.cluster_marginals().values())),'seconds':elapsed},'comparisons':{}}
    matrix_outputs={'full_probabilities':pairs,'full_log_probabilities':logs,'scores':scores}
    if baseline is not None:
        result['feature_baselines']={'metadata':baseline['metadata'],'methods':{}}
        candidates=[]
        for name,values in baseline['methods'].items():
            assignments[name]=values['labels']
            result['feature_baselines']['methods'][name]={**values,'labels':values['labels'].tolist(),
                'agreement_with_full_MAP_ARI':float(adjusted_rand_score(full_labels,values['labels']))}
            matched=next((row for row in values['candidates'] if row['k']==len(np.unique(full_labels)) and row['status']=='evaluated'),None)
            if matched is not None:
                result['feature_baselines']['methods'][name]['matched_full_MAP_K']={
                    'k':matched['k'],'labels':matched['labels'],'silhouette':matched['silhouette'],
                    'agreement_with_full_MAP_ARI':float(adjusted_rand_score(full_labels,matched['labels'])),
                    'interpretation':'fixed-K diagnostic only; K matched to MAP count, never trained on MAP labels'}
            candidates.extend({'method':name,**row,'labels':json.dumps(row['labels']),'warnings':json.dumps(row['warnings'])} for row in values['candidates'])
        pd.DataFrame(candidates).to_csv(output/'baseline_candidates.csv',index=False)
        matrix_outputs.update(expression_features=feature_array,feature_distances=distances,knn_adjacency=baseline['knn_adjacency'])
    tree_logs=[]
    for method in ('average','complete'):
        tree=fit_hierarchy(scores,temperature=1.,method=method); z=hierarchy_geometry(scores,method)
        candidates=[]; best=None
        for k in range(2,n):
            labels=cut_tree(z,n_clusters=k).ravel()
            silhouette=float(silhouette_score(distances,labels,metric='precomputed'))
            candidates.append({'k':k,'silhouette':silhouette})
            if best is None or silhouette>best[0]: best=(silhouette,labels)
        assert best is not None
        normal=best[1]; restricted=partition_labels(tree.map_clustering().masks,n)
        assignments[method+'_restricted_MAP']=restricted; assignments[method+'_ordinary_HCA']=normal
        tree_log=restricted_log_pairs(tree); tree_logs.append(tree_log)
        np.testing.assert_allclose(np.exp(tree_log),tree.pairwise_marginals(),atol=1e-12)
        log_mass=tree.log_partition-full.log_partition
        if log_mass>1e-8: raise AssertionError('restricted normalizer exceeds full normalizer')
        feasible=all(mask in tree.energies for mask in full.map_clustering().masks)
        upper=np.triu_indices(n,1)
        result['comparisons'][method]={'full_MAP_is_tree_cut':feasible,'restricted_MAP_clusters':[[str(ids[i]) for i in block] for block in tree.map_clustering().clusters],
            'restricted_log_partition':tree.log_partition,'log_retained_full_mass':min(0.,log_mass),'retained_full_mass':float(np.exp(min(0.,log_mass))),
            'retained_mass_interpretation':'floating-point estimate; 1.0 does not establish identical supports or identical rare-event probabilities',
            'restricted_MAP_agreement_with_full_ARI':float(adjusted_rand_score(full_labels,restricted)),
            'ordinary_K':len(np.unique(normal)),'ordinary_K_selection':'maximum silhouette on '+selection_geometry+'; smaller K breaks ties',
            'ordinary_candidates':candidates,'ordinary_agreement_with_full_ARI':float(adjusted_rand_score(full_labels,normal)),
            'pair_probability_RMSE_vs_full':float(np.sqrt(np.mean((np.exp(tree_log[upper])-pairs[upper])**2))),
            'maximum_absolute_log_pair_difference':float(np.max(np.abs(tree_log[upper]-logs[upper])))}
        matrix_outputs[method+'_probabilities']=np.exp(tree_log); matrix_outputs[method+'_log_probabilities']=tree_log
    pd.DataFrame(assignments).to_csv(output/'assignments.csv',index=False)
    np.savez_compressed(output/'inference_arrays.npz',sample_ids=ids,**matrix_outputs)
    # Preserve numerical graph-size diagnostics without rendering an unselected figure.
    result['full_trellis_graph']={'nonempty_vertices':full.n_vertices,'edges':n*(1 << (n-1))-n,'subset_states':1 << n}
    (output/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result







