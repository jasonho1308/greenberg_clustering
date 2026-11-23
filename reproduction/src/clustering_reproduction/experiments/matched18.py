"""Frozen matched-18 preparation and fresh unrestricted inference for 8.

The nine pairs are a predeclared, C1/C2-balanced technical illustration, not
an independently discovered subtype cohort. Source features were selected for
C1/C2 differential expression. Clinical responses are joined only after fitting.
No archived posterior/checkpoint is read, and no figures are generated here.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import scipy
from scipy.cluster.hierarchy import cut_tree
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.spatial.distance import pdist, squareform
import sklearn
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits

DESIGN = Path('resources/selected/matched18')
SOURCE = Path('resources/subtypes/etv6_runx1_signature')
RESULT = Path('results/selected/matched18')
PREPARE_OUTPUTS = ('prepared.npz', 'selection_validation.json')
INFERENCE_OUTPUTS = (
    'model_inputs.npz', 'full_DP_checkpoint.npz', 'inference_arrays.npz',
    'assignments.csv', 'assignments_with_metadata_and_response.csv', 'methods.csv',
    'baseline_candidates.json', 'HCA_candidates.json', 'metrics.json',
    'inference_verification.json', 'average_leaf_annotations.csv',
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path, value):
    def encode(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    path.write_text(json.dumps(value, default=encode, indent=2, allow_nan=False) + '\n')


def validate_design(project_root, *, verify_optimization=True):
    """Validate frozen identities; a solver certifies cost, never reselects them."""
    root = Path(project_root).resolve()
    design = root / DESIGN
    plan = json.loads((design / 'analysis_plan.json').read_text())
    provenance = json.loads((design / 'provenance.json').read_text())
    for filename, receipt in provenance['files'].items():
        if sha256(design / filename) != receipt['sha256']:
            raise ValueError(f'frozen design/reference hash mismatch: {filename}')
    criteria = json.loads((design / 'selection_criteria_before_fitting.json').read_text())
    if criteria != plan['selection']:
        raise ValueError('frozen criteria differ from frozen plan')
    for path, expected in plan['source_inputs_sha256'].items():
        # Drug CSV is relocated verbatim so historical results may be archived.
        source = design / 'mercaptopurine_all_available.csv' if path.endswith('mercaptopurine_all_available.csv') else root / path
        if sha256(source) != expected:
            raise ValueError(f'original source hash mismatch: {path}')
    meta = pd.read_csv(root / SOURCE / 'sample_metadata.csv', dtype={'sample_id': str})
    available = pd.read_csv(design / 'mercaptopurine_all_available.csv', usecols=['id'], dtype=str).rename(columns={'id': 'sample_id'})
    assert available.sample_id.is_unique and meta.sample_id.is_unique
    eligible = meta.merge(available, on='sample_id', how='inner', validate='one_to_one', sort=False)
    eligible['age'] = pd.to_numeric(eligible.age, errors='coerce')
    eligible = eligible.dropna(subset=['age', 'sex', 'source_WBC']).copy()
    assert set(eligible.sex) <= {'Female', 'Male'}
    assert set(eligible.source_WBC) <= {'<50', '>=50'}
    assert eligible.published_subgroup.value_counts().to_dict() == plan['eligible_complete_metadata_counts']
    a = eligible[eligible.published_subgroup == 'C1'].reset_index(drop=True)
    b = eligible[eligible.published_subgroup == 'C2'].reset_index(drop=True)
    edges = []
    for i, ra in a.iterrows():
        for j, rb in b.iterrows():
            gap = abs(float(ra.age) - float(rb.age))
            if ra.sex == rb.sex and ra.source_WBC == rb.source_WBC and gap <= criteria['caliper_years']:
                edges.append((i, j, gap))
    assert len(edges) == plan['candidate_pairs']
    pairs = pd.read_csv(design / 'matched_pairs.csv')
    chosen = pd.read_csv(design / 'selected_patient_metadata.csv', dtype={'sample_id': str})
    ids = np.asarray(plan['selected_IDs'], dtype=str)
    assert len(ids) == len(set(ids)) == 18 and len(pairs) == 9
    np.testing.assert_array_equal(pairs.pair_id, np.arange(1, 10))
    np.testing.assert_array_equal(pairs[['C1_id', 'C2_id']].to_numpy().ravel(), ids)
    np.testing.assert_array_equal(chosen.sample_id, ids)
    np.testing.assert_array_equal(chosen.matched_pair, np.repeat(np.arange(1, 10), 2))
    expected_meta = meta.set_index('sample_id').loc[ids].reset_index()
    pd.testing.assert_frame_equal(chosen.drop(columns='matched_pair'), expected_meta)
    for row in pairs.itertuples():
        c1, c2 = a.iloc[row.C1_index], b.iloc[row.C2_index]
        assert (c1.sample_id, c2.sample_id) == (row.C1_id, row.C2_id)
        assert c1.sex == c2.sex == row.sex and c1.source_WBC == c2.source_WBC == row.source_WBC
        np.testing.assert_allclose([c1.age, c2.age], [row.C1_age, row.C2_age], atol=1e-12, rtol=0)
        gap = abs(c1.age - c2.age)
        assert gap <= criteria['caliper_years']
        np.testing.assert_allclose(gap, row.age_gap_years, atol=1e-12, rtol=0)
    total = float(pairs.age_gap_years.sum())
    np.testing.assert_allclose(total, plan['matching_solver_objective'], atol=1e-12, rtol=0)
    optimization = {'executed': False}
    if verify_optimization:
        matrix = lil_matrix((len(a) + len(b) + 1, len(edges)))
        for k, (i, j, gap) in enumerate(edges):
            matrix[i, k] = matrix[len(a) + j, k] = matrix[-1, k] = 1
        lower = np.zeros(matrix.shape[0])
        upper = np.ones(matrix.shape[0])
        lower[-1] = upper[-1] = 9
        solution = milp(np.array([e[2] for e in edges]), integrality=np.ones(len(edges)),
                        bounds=Bounds(0, 1), constraints=LinearConstraint(matrix.tocsr(), lower, upper),
                        options={'mip_rel_gap': 0., 'time_limit': 60.})
        if not solution.success or solution.status != 0:
            raise RuntimeError(f'matching optimality verification failed: {solution.message}')
        np.testing.assert_allclose(solution.fun, total, atol=1e-10, rtol=0)
        optimization = {'executed': True, 'status': int(solution.status), 'mip_gap': float(solution.mip_gap),
                        'objective': float(solution.fun), 'frozen_objective': total,
                        'solver_identities_used': False, 'tie_handling': 'retain frozen pair order, never solver identities'}
    with np.load(root / SOURCE / 'prepared.npz', allow_pickle=False) as full:
        full_ids, full_x = full['sample_ids'], full['expression']
        full_truth, genes = full['labels'], full['feature_ids']
    assert full_x.shape == (194, 252) and len(set(full_ids)) == 194
    index = {sid: i for i, sid in enumerate(full_ids)}
    indices = np.array([index[sid] for sid in ids])
    x, truth = full_x[indices], full_truth[indices]
    assert x.shape == (18, 252) and np.isfinite(x).all() and Counter(truth) == {'C1': 9, 'C2': 9}
    np.testing.assert_array_equal(truth, chosen.published_subgroup)
    report = {'status': 'PASS', 'analysis_plan_sha256': sha256(design / 'analysis_plan.json'),
              'frozen_IDs_and_order_verified': True, 'source_values_unchanged': True,
              'no_local_scaling_or_gene_selection': True, 'matched_pairs': 9,
              'source_n_samples': 194, 'n_samples': 18, 'n_features': 252,
              'candidate_pairs': len(edges), 'age_gap_total_years': total,
              'matching_optimization': optimization, 'source_feature_label_conditioning': True,
              'feature_caveat': criteria['feature_caveat']}
    return {'expression': x, 'sample_ids': ids, 'feature_ids': genes, 'labels': truth, 'source_indices': indices}, report


def prepare(project_root):
    root = Path(project_root).resolve()
    arrays, report = validate_design(root)
    out = root / RESULT
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'prepared.npz', **arrays)
    _json(out / 'selection_validation.json', report)
    return report


def verify_inference(project_root):
    """Compare fresh results to historical evidence, never use it to fit."""
    root = Path(project_root).resolve()
    out, design = root / RESULT, root / DESIGN
    summary = json.loads((out / 'metrics.json').read_text())
    reference = json.loads((design / 'reference_metrics.json').read_text())
    assert summary['full_exact_executed'] and not summary['cached_posterior_loaded']
    assert summary['scores_sha256'] == reference['scores_sha256']
    full_keys = ['log_partition', 'MAP_log_energy', 'MAP_log_probability', 'MAP_probability', 'expected_clusters']
    full_diffs = {}
    for key in full_keys:
        actual, expected = summary['full'][key], reference['full'][key]
        np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
        full_diffs[key] = float(actual - expected)
    assert summary['full']['clusters'] == reference['full']['clusters']
    c, ref = summary['tree_comparisons']['average'], reference['tree_comparisons']['average']
    for key, expected in ref.items():
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            np.testing.assert_allclose(c[key], expected, atol=1e-10, rtol=1e-10)
        else:
            assert c[key] == expected, key
    assignments = pd.read_csv(out / 'assignments.csv')
    old_assignments = pd.read_csv(design / 'reference_assignments.csv')
    pd.testing.assert_frame_equal(assignments, old_assignments[assignments.columns])
    ref_methods = {row['method']: row for row in reference['methods']}
    for row in summary['methods']:
        for key, value in row.items():
            if key == 'method':
                continue
            np.testing.assert_allclose(value, ref_methods[row['method']][key], atol=1e-10, rtol=1e-10)
    leaves = pd.read_csv(out / 'average_leaf_annotations.csv')
    ref_order = json.loads((design / 'reference_plot_verification.json').read_text())['average']['leaf_source_indices']
    assert leaves.sample_id.tolist() == assignments.sample_id.iloc[ref_order].tolist()
    with np.load(out / 'inference_arrays.npz', allow_pickle=False) as arrays:
        with np.load(out / 'full_DP_checkpoint.npz', allow_pickle=False) as dp:
            np.testing.assert_allclose(dp['logZ'][-1], summary['full']['log_partition'], atol=1e-12, rtol=0)
            masks = np.arange(1, len(dp['logZ']), dtype=np.int64)
            block_logs = dp['energies'][1:] + dp['logZ'][(len(dp['logZ']) - 1) ^ masks] - dp['logZ'][-1]
            from scipy.special import logsumexp
            independent_logs = np.zeros((18, 18))
            for i in range(18):
                for j in range(i + 1, 18):
                    contains = ((masks & (1 << i)) != 0) & ((masks & (1 << j)) != 0)
                    independent_logs[i, j] = independent_logs[j, i] = float(logsumexp(block_logs[contains]))
            np.testing.assert_allclose(independent_logs, arrays['full_log_probabilities'], atol=1e-8, rtol=1e-10)
        for prefix in ('full', 'average'):
            probabilities = arrays[prefix + '_probabilities']
            np.testing.assert_allclose(probabilities, probabilities.T, atol=1e-12)
            np.testing.assert_allclose(np.diag(probabilities), 1., atol=1e-12)
            assert np.all((probabilities >= 0) & (probabilities <= 1 + 1e-10))
            np.testing.assert_allclose(np.exp(arrays[prefix + '_log_probabilities']), probabilities, atol=1e-12, rtol=1e-10)
    result = {'status': 'PASS', 'fresh_unrestricted_inference': True,
              'full_metric_differences_vs_original': full_diffs, 'all_selected_assignments_identical': True,
              'average_comparison_metrics_match_original': True, 'all_method_metrics_match_original': True,
              'all_full_pairwise_log_posteriors_independently_recomputed': True,
              'leaf_source_indices': ref_order, 'average_leaforder_matches_original': True,
              'no_unselected_figures_generated': True}
    _json(out / 'inference_verification.json', result)
    return result


def infer(project_root):
    # Import only numerical entrypoints; never invoke the historical multi-plot runs.
    from clustering_reproduction.full_inference_comparison import fit_full, feasibility, restricted_log_pairs
    from greenberg_clustering.large import fit_hierarchy
    from greenberg_clustering.partition_utils import partition_labels
    from clustering_reproduction.feature_baselines import feature_baselines
    from clustering_reproduction.tree_visualization import hierarchy_geometry
    from scipy.cluster.hierarchy import leaves_list

    root = Path(project_root).resolve()
    out, design = root / RESULT, root / DESIGN
    expected, validation = validate_design(root, verify_optimization=False)
    with np.load(out / 'prepared.npz', allow_pickle=False) as prepared:
        for key, value in expected.items():
            np.testing.assert_array_equal(prepared[key], value)
    selection = json.loads((out / 'selection_validation.json').read_text())
    assert selection['status'] == 'PASS' and selection['matching_optimization']['executed']
    assert selection['analysis_plan_sha256'] == validation['analysis_plan_sha256']
    x, ids, genes, truth = (expected[k] for k in ('expression', 'sample_ids', 'feature_ids', 'labels'))
    assert feasibility(18)['feasible_under_safety_limit']
    distances = squareform(pdist(x, metric='euclidean'))
    scores = float(distances[np.triu_indices(18, 1)].mean()) - distances
    np.fill_diagonal(scores, 0)
    np.savez_compressed(out / 'model_inputs.npz', expression=x, sample_ids=ids, feature_ids=genes, distances=distances, scores=scores)
    started = time.perf_counter()
    print('STARTING_UNRESTRICTED_FULL_EXACT n=18; no cached posterior; max_items=18', flush=True)
    with threadpool_limits(limits=1):
        st = time.perf_counter()
        full = fit_full(scores, max_items=18)
        full_fit_seconds = time.perf_counter() - st
        full_map = full.map_clustering()
        full_labels = partition_labels(full_map.masks, 18)
        state_count = 1 << 18
        logz = np.array([full._log_z[i] for i in range(state_count)])
        best = np.array([full._best[i] for i in range(state_count)])
        choice = np.array([full._choice.get(i, 0) for i in range(state_count)], dtype=np.int64)
        np.savez_compressed(out / 'full_DP_checkpoint.npz', energies=full._energies, logZ=logz, best=best, choice=choice)
        print('FULL_DP_DONE seconds=', full_fit_seconds, 'K=', len(full_map.masks), 'logZ=', full.log_partition, flush=True)
        st = time.perf_counter()
        full_pairs, full_logpairs = full.pairwise_marginals(), full.pairwise_log_marginals()
        np.testing.assert_allclose(np.exp(full_logpairs), full_pairs, rtol=1e-10, atol=1e-12)
        posterior_seconds = time.perf_counter() - st
        full_summary = {'scope': 'unrestricted full exact over all partitions of the18 fixed patients',
                        'n_subset_states': state_count, 'n_nonempty_cluster_vertices': full.n_vertices,
                        'fit_seconds': full_fit_seconds, 'posterior_seconds': posterior_seconds,
                        'log_partition': full.log_partition, 'MAP_log_energy': full_map.log_energy,
                        'MAP_log_probability': full_map.log_probability, 'MAP_probability': float(np.exp(full_map.log_probability)),
                        'K': len(full_map.masks), 'clusters': [[str(ids[i]) for i in block] for block in full_map.clusters],
                        'cluster_sizes': [len(block) for block in full_map.clusters],
                        'expected_clusters': float(sum(full.cluster_marginals().values()))}
        model = fit_hierarchy(scores, temperature=1., method='average')
        m = model.map_clustering()
        labels = partition_labels(m.masks, 18)
        pairs, logs = model.pairwise_marginals(), restricted_log_pairs(model)
        np.testing.assert_allclose(np.exp(logs), pairs, rtol=1e-10, atol=1e-12)
        z = hierarchy_geometry(scores, 'average')
        full_cut_in_tree = all(mask in model.energies for mask in full_map.masks)
        assert m.log_energy <= full_map.log_energy + 1e-8 and model.log_partition <= full.log_partition + 1e-8
        if full_cut_in_tree:
            assert abs(m.log_energy - full_map.log_energy) < 1e-8
        candidates, best_hca = [], None
        for k in range(2, 18):
            hard = cut_tree(z, n_clusters=k).ravel()
            sil = float(silhouette_score(distances, hard, metric='precomputed'))
            candidates.append({'k': k, 'silhouette': sil})
            if best_hca is None or sil > best_hca[0]:
                best_hca = (sil, hard)
        assert best_hca is not None
        upper = np.triu_indices(18, 1)
        logmass = min(0., model.log_partition - full.log_partition)
        comparison = {'scope': 'exact within this hierarchy only', 'restricted_MAP_K': len(m.masks),
                      'restricted_MAP_clusters': [[str(ids[i]) for i in block] for block in m.clusters],
                      'restricted_MAP_log_energy': m.log_energy, 'restricted_log_partition': model.log_partition,
                      'unrestricted_MAP_is_valid_tree_cut': bool(full_cut_in_tree),
                      'restricted_MAP_vs_full_ARI': float(adjusted_rand_score(full_labels, labels)),
                      'MAP_objective_loss_vs_full': float(full_map.log_energy - m.log_energy),
                      'log_retained_full_posterior_mass': logmass, 'retained_full_posterior_mass': float(np.exp(logmass)),
                      'retained_mass_note': 'floating-point estimate; a rounded1 does not prove supports identical',
                      'pairwise_probability_RMSE_vs_full': float(np.sqrt(np.mean((pairs[upper] - full_pairs[upper]) ** 2))),
                      'maximum_absolute_log_pair_difference': float(np.max(np.abs(logs[upper] - full_logpairs[upper]))),
                      'ordinary_HCA_K': len(np.unique(best_hca[1]))}
        baselines = feature_baselines(x, graph_neighbors=3, seed=3353)
        assignments = {'full_exact_MAP': full_labels, 'average_restricted_MAP': labels, 'average_ordinary_HCA': best_hca[1]}
        assignments.update({name: result['labels'] for name, result in baselines['methods'].items()})
    method_records = []
    for name, assignment in assignments.items():
        k = len(np.unique(assignment))
        method_records.append({'method': name, 'K': k, 'ARI_vs_published_C1_C2': float(adjusted_rand_score(truth, assignment)),
                               'NMI_vs_published_C1_C2': float(normalized_mutual_info_score(truth, assignment)),
                               'ARI_vs_full_MAP': float(adjusted_rand_score(full_labels, assignment)),
                               'silhouette': float(silhouette_score(distances, assignment, metric='precomputed')) if 1 < k < 18 else None})
    frame = pd.DataFrame({'sample_id': ids, 'published_subgroup': truth, **assignments})
    frame.to_csv(out / 'assignments.csv', index=False)
    meta = pd.read_csv(design / 'selected_patient_metadata.csv', dtype={'sample_id': str})
    drug = pd.read_csv(design / 'mercaptopurine_all_available.csv', dtype={'id': str})
    outcomes = frame.merge(meta.drop(columns=['published_subgroup']), on='sample_id', validate='one_to_one', sort=False).merge(
        drug.rename(columns={'id': 'sample_id', 'published_group': 'drug_source_group'}), on='sample_id', validate='one_to_one', sort=False)
    assert len(outcomes) == 18 and outcomes.mercaptopurine_normalized_LC50.notna().all()
    assert outcomes.published_subgroup.equals(outcomes.drug_source_group)
    np.testing.assert_array_equal(outcomes.sample_id.to_numpy(), ids)
    outcomes.to_csv(out / 'assignments_with_metadata_and_response.csv', index=False)
    pd.DataFrame(method_records).to_csv(out / 'methods.csv', index=False)
    leaf = outcomes.iloc[leaves_list(z)].copy()
    leaf.insert(0, 'leaf_position', np.arange(1, 19))
    leaf.to_csv(out / 'average_leaf_annotations.csv', index=False)
    np.savez_compressed(out / 'inference_arrays.npz', expression=x, sample_ids=ids, feature_ids=genes,
                        scores=scores, distances=distances, average_linkage=z, full_probabilities=full_pairs,
                        full_log_probabilities=full_logpairs, average_probabilities=pairs, average_log_probabilities=logs)
    _json(out / 'baseline_candidates.json', baselines)
    _json(out / 'HCA_candidates.json', {'average': candidates})
    summary = {'status': 'full exact and average-tree comparison completed',
               'analysis_plan_sha256': validation['analysis_plan_sha256'], 'n_patients': 18, 'n_genes': 252,
               'full_exact_executed': True, 'cached_posterior_loaded': False, 'random_sample_selection': False,
               'source_feature_label_conditioning': True, 'labels_used_in_matching': True,
               'labels_or_outcomes_used_in_local_numerical_fitting': False, 'all_methods_share_identical_scores': True,
               'scores_sha256': hashlib.sha256(scores.tobytes()).hexdigest(), 'full': full_summary,
               'tree_comparisons': {'average': comparison}, 'methods': method_records,
               'total_seconds': time.perf_counter() - started,
               'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}
    _json(out / 'metrics.json', summary)
    verification = verify_inference(root)
    print(json.dumps({'status': verification['status'], 'full': full_summary, 'average': comparison}, indent=2), flush=True)
    return summary
