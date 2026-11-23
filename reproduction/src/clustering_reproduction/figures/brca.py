"""5: original historical BRCA-11, with independent source subtype annotations.

Preparation verifies the eleven raw historical files and recomputes only the
partitions needed here. Rendering never reads the old results/original_brca11
cache, an existing figure, or a published score matrix. Layout, palettes and
wording follow the original annotate_brca_dendrogram.py presentation recipe.
The source subtype strip is annotation, not supervised training or accuracy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, dendrogram
from sklearn.metrics import silhouette_score

from greenberg_clustering.partition_utils import partition_labels
from clustering_reproduction.feature_baselines import feature_baselines
from clustering_reproduction.full_inference_comparison import aligned_display_labels, _palette, fit_full
from greenberg_clustering.large import fit_hierarchy
from clustering_reproduction.original_brca import load_original
from greenberg_clustering.paper_model import preprocess_expression
from clustering_reproduction.tree_visualization import hierarchy_geometry

SOURCE_DIR = Path('resources/paper/original_tcga_brca11')
PREPARED_DIR = Path('results/selected/brca11')
FIGURE_PATH = Path('results/paper/figure_5.png')
REFERENCE_SHA256 = 'a2b64a035b9588571de1952f0422d533df04ae6f8517447b1789bae7fc740000'
COLUMN_NAMES = (
    ('full_exact_MAP', 'Full exact MAP'),
    ('average_restricted_MAP', 'Restricted MAP'),
    ('average_ordinary_HCA', 'Ordinary HCA'),
    ('kmeans', 'K-means'),
    ('knn_graph_spectral', 'kNN-graph spectral'),
)
SUBTYPE_CODES = ('Basal', 'LumA', 'LumB', 'Her2')
SUBTYPE_NAMES = ('Basal-like', 'Luminal A', 'Luminal B', 'HER2-enriched')
SUBTYPE_COLORS = ('#8B5CC7', '#DFE6EE', '#E6C44A', '#CB79A7')
SETTINGS = {'top_genes': 3000, 'epsilon': 1e-16, 'log_base': 2,
            'temperature': 1.0, 'graph_neighbors': 3, 'baseline_seed': 3353,
            'hierarchy': 'average', 'objective': 'within',
            'silhouette_candidate_k': list(range(2, 11))}


def _under_root(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def join_annotations(mapping, annotations):
    """Require literal, unique label/case/sample/RNA-aliquot identity matches.

    No UUID/barcode normalization, truncated barcodes, case-only fallback, or
    inferred PAM50 labels are permitted. This is the released 2018 annotation,
    not a newly computed PAM50 classification of these eleven expression files.
    """
    if len(mapping) != 11 or len(annotations) != 11:
        raise ValueError('exactly eleven original samples and annotations required')
    labels = [row['label'] for row in mapping]
    reference_labels = [row['paper_label'] for row in annotations]
    if len(set(labels)) != 11 or len(set(reference_labels)) != 11 or set(labels) != set(reference_labels):
        raise ValueError('source annotation labels must match the original samples uniquely')
    for rows, field in ((mapping, 'aliquot_submitter_id'), (annotations, 'TCGA_RNA_aliquot_id')):
        if len({row[field] for row in rows}) != 11:
            raise ValueError('each source annotation must have a distinct exact RNA aliquot')
    reference = {row['paper_label']: row for row in annotations}
    joined = []
    for sample in mapping:
        row = reference[sample['label']]
        for original, annotation in (('case_submitter_id', 'TCGA_case_id'),
                                     ('sample_submitter_id', 'TCGA_sample_id'),
                                     ('aliquot_submitter_id', 'TCGA_RNA_aliquot_id')):
            if sample[original] != row[annotation]:
                raise ValueError(f'exact annotation identity mismatch: {sample["label"]}, {annotation}')
        code = row['Subtype_mRNA']
        if code not in SUBTYPE_CODES or row['intrinsic_subtype_reference'] != SUBTYPE_NAMES[SUBTYPE_CODES.index(code)]:
            raise ValueError('source subtype code and displayed name disagree')
        if row['Subtype_Selected'] != 'BRCA.' + code:
            raise ValueError('unexpected source subtype family')
        joined.append(row)
    return joined


def prepare_brca(project_root, output_dir=PREPARED_DIR):
    """Numerical-only preparation from verified raw data; no plot side effects."""
    root = Path(project_root).resolve()
    source = root / SOURCE_DIR
    output = _under_root(root, output_dir)
    loaded = load_original(source)  # Pinned official manifest + every raw MD5/size.
    reference_path = source / 'subtypes/reference_labels_primary_2018.csv'
    if _sha256(reference_path) != REFERENCE_SHA256:
        raise ValueError('released source subtype reference checksum changed')
    with reference_path.open(newline='') as stream:
        annotations = join_annotations(loaded['mapping'], list(csv.DictReader(stream)))
    prepared = preprocess_expression(loaded['expression'], top_genes=3000,
                                     epsilon=1e-16, log_base=2)
    ids, scores = loaded['labels'], prepared.scores
    baseline = feature_baselines(prepared.log_expression, graph_neighbors=3, seed=3353)
    distances = baseline['distances']
    expected_scores = distances[np.triu_indices(11, 1)].mean() - distances
    np.fill_diagonal(expected_scores, 0)
    np.testing.assert_allclose(scores, expected_scores, atol=1e-8, rtol=1e-10)
    full = fit_full(scores, max_items=18)
    tree = fit_hierarchy(scores, temperature=1., method='average')
    z = hierarchy_geometry(scores, 'average')
    leaves = np.asarray(dendrogram(z, no_plot=True)['leaves'], dtype=int)
    # Check the displayed tree is exactly the restricted inference support.
    masks = [1 << i for i in range(11)]
    for row in z:
        left, right = int(row[0]), int(row[1])
        mask = masks[left] | masks[right]
        if tree.children[mask] != (masks[left], masks[right]):
            raise AssertionError('average linkage display differs from inference support')
        masks.append(mask)
    candidates, best = [], None
    for k in range(2, 11):
        labels = cut_tree(z, n_clusters=k).ravel()
        score = float(silhouette_score(distances, labels, metric='precomputed'))
        candidates.append({'k': k, 'silhouette': score, 'labels': labels.tolist()})
        if best is None or score > best['silhouette']:
            best = candidates[-1]  # Ascending K gives smaller-K tie breaking.
    if best is None:
        raise AssertionError('no ordinary-HCA silhouette candidates were evaluated')
    full_map, restricted_map = full.map_clustering(), tree.map_clustering()
    table = pd.DataFrame({
        'sample_id': ids,
        'TCGA_case_id': [row['TCGA_case_id'] for row in annotations],
        'full_exact_MAP': partition_labels(full_map.masks, 11),
        'kmeans': baseline['methods']['kmeans']['labels'],
        'knn_graph_spectral': baseline['methods']['knn_graph_spectral']['labels'],
        'average_restricted_MAP': partition_labels(restricted_map.masks, 11),
        'average_ordinary_HCA': best['labels'],
        'reference_subtype': [row['intrinsic_subtype_reference'] for row in annotations],
        'source_Subtype_mRNA': [row['Subtype_mRNA'] for row in annotations],
        'RNA_aliquot': [row['TCGA_RNA_aliquot_id'] for row in annotations],
    })
    full_groups = [[str(ids[i]) for i in block] for block in full_map.clusters]
    expected_groups = {frozenset(['a8f5']), frozenset(['6a88', '0232']),
                       frozenset(['7b57', '73ac', '28a2', 'c532', '200e', '62da', '74ca', 'd6fa'])}
    if {frozenset(group) for group in full_groups} != expected_groups:
        raise AssertionError('raw-data full MAP does not match published Appendix P')
    log_mass = float(tree.log_partition - full.log_partition)
    if log_mass > 1e-8:
        raise AssertionError('restricted normalizer exceeds the full normalizer')
    metadata = {
        'schema': 'selected-brca11-5-v1', 'n_samples': 11, 'settings': SETTINGS,
        'preprocessing': prepared.metadata,
        'preprocessing_provenance': 'log2 and epsilon empirically recovered, not author-code provenance',
        'raw_expression_shape': list(loaded['expression'].shape),
        'selected_feature_shape': list(prepared.log_expression.shape),
        'original_files_verified': loaded['file_checks'],
        'source_sha256': {str(path.relative_to(root)): _sha256(path) for path in
                          [source / 'official_retirement_manifest.tsv', source / 'sample_mapping.json',
                           reference_path] + [source / 'raw' / row['filename'] for row in loaded['mapping']]},
        'raw_data_recomputed': True, 'cached_original_results_used_as_input': False,
        'annotations_used_for_fitting_or_K_selection': False,
        'unique_exact_aliquot_annotations': len({row['RNA_aliquot'] for row in table.to_dict('records')}),
        'full': {'log_partition': float(full.log_partition), 'MAP_log_energy': float(full_map.log_energy),
                 'MAP_probability': float(np.exp(full_map.log_probability)), 'MAP_clusters': full_groups},
        'average': {'restricted_log_partition': float(tree.log_partition),
                    'restricted_MAP_clusters': [[str(ids[i]) for i in block] for block in restricted_map.clusters],
                    'full_MAP_is_tree_cut': all(mask in masks for mask in full_map.masks),
                    'log_retained_full_mass': min(0., log_mass),
                    'retained_full_mass': float(np.exp(min(0., log_mass))),
                    'ordinary_K': int(best['k']), 'ordinary_candidates': candidates},
        'feature_baselines': {'metadata': baseline['metadata'], 'methods': {
            name: {**values, 'labels': values['labels'].tolist()}
            for name, values in baseline['methods'].items()}},
        'leaf_order': ids[leaves].tolist(),
        'caveats': [
            'Within-only block energies, T=1. Full MAP is not restricted to the displayed tree.',
            'The tree is a display scaffold; height is shifted Euclidean dissimilarity, not confidence.',
            'HCA, K-means and spectral K maximize the same Euclidean silhouette over K=2..10.',
            'Source molecular subtype annotations do not train inference or baseline selection.',
            'Display cluster colour matching is not subtype accuracy or calibrated clinical confidence.',
            'Retained mass is a floating-point estimate; 1.0 does not establish identical supports.',
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / 'assignments.csv', index=False)
    np.savez_compressed(output / 'arrays.npz', sample_ids=ids, scores=scores,
                        average_linkage=z, leaf_order=leaves,
                        full_masks=np.asarray(full_map.masks, dtype=np.int64),
                        restricted_masks=np.asarray(restricted_map.masks, dtype=np.int64),
                        selected_feature_indices=prepared.selected_indices,
                        feature_distances=distances)
    metadata['artifact_sha256'] = {name: _sha256(output / name) for name in ('arrays.npz', 'assignments.csv')}
    _write_json(output / 'metrics.json', metadata)
    return metadata


def _load_prepared(directory):
    metadata = json.loads((directory / 'metrics.json').read_text())
    if metadata['schema'] != 'selected-brca11-5-v1' or metadata['settings'] != SETTINGS:
        raise ValueError('5 preparation schema/settings mismatch; rerun prepare_brca.py')
    for name, digest in metadata['artifact_sha256'].items():
        if _sha256(directory / name) != digest:
            raise ValueError(f'5 preparation checksum failed: {name}')
    table = pd.read_csv(directory / 'assignments.csv', dtype={'sample_id': str})
    with np.load(directory / 'arrays.npz', allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    np.testing.assert_array_equal(arrays['sample_ids'], table.sample_id.to_numpy())
    for key, column in (('full_masks', 'full_exact_MAP'), ('restricted_masks', 'average_restricted_MAP')):
        np.testing.assert_array_equal(partition_labels(arrays[key], 11), table[column].to_numpy())
    return arrays, table, metadata


def render_5(project_root, output=FIGURE_PATH, prepared_dir=PREPARED_DIR):
    """Render only the selected figure (+ SVG/PDF and data/verification sidecars)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    root = Path(project_root).resolve()
    output = _under_root(root, output)
    if output.suffix.lower() != '.png':
        raise ValueError('--output must be a PNG path')
    directory = _under_root(root, prepared_dir)
    arrays, table, metadata = _load_prepared(directory)
    ids, z = arrays['sample_ids'], arrays['average_linkage']
    n = len(ids)
    full_labels = table.full_exact_MAP.to_numpy()
    display = [full_labels] + [aligned_display_labels(table[column].to_numpy(), full_labels)
                              for column, _ in COLUMN_NAMES[1:]]
    colors = _palette(max(int(labels.max()) for labels in display) + 1)
    leaves = arrays['leaf_order']
    if ids[leaves].tolist() != metadata['leaf_order']:
        raise ValueError('prepared leaf order disagrees with metadata')
    full_cut = arrays['full_masks'].tolist()
    tree_cut = set(arrays['restricted_masks'].tolist())
    # Keep the original 5 presentation recipe, not the older unannotated plot.
    with plt.rc_context({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42}):
        fig = plt.figure(figsize=(14, 10.6), facecolor='white')
        grid = fig.add_gridspec(7, 1, height_ratios=[8] + [.5] * 5 + [.75])
        axis = fig.add_subplot(grid[0])
        actual_leaves = dendrogram(z, ax=axis, no_labels=True, color_threshold=0,
                                   above_threshold_color='#888888')['leaves']
        np.testing.assert_array_equal(actual_leaves, leaves)
        positions = {int(leaf): float(5 + 10 * i) for i, leaf in enumerate(leaves)}
        masks = [1 << i for i in range(n)]
        heights = {i: 0. for i in range(n)}
        for k, row in enumerate(z):
            left, right = int(row[0]), int(row[1])
            node = n + k
            masks.append(masks[left] | masks[right])
            positions[node] = (positions[left] + positions[right]) / 2
            heights[node] = float(row[2])
        for node, mask in enumerate(masks):
            if mask in tree_cut:
                axis.scatter(positions[node], heights[node], s=90, facecolors='none',
                             edgecolors='black', marker='o', zorder=5)
            if mask in full_cut:
                cluster = full_cut.index(mask)
                axis.scatter(positions[node], heights[node], s=32, c=[colors[cluster]],
                             edgecolors='black', marker='D', linewidths=.5, zorder=6)
        axis.set_ylabel('Hierarchy dissimilarity: max(W) − W')
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(axis='x', labelbottom=False, bottom=False)
        axis.margins(y=.12)
        axis.set_ylim(bottom=-7)  # Original 5 fix: show the height-zero singleton marker.
        for i, ((_, name), labels) in enumerate(zip(COLUMN_NAMES, display)):
            band = fig.add_subplot(grid[i + 1], sharex=axis)
            band.imshow(labels[leaves][None, :], aspect='auto', interpolation='nearest',
                        extent=(0, 10*n, 0, 1), cmap=ListedColormap(colors), vmin=-.5, vmax=len(colors)-.5)
            band.set_yticks([])
            band.set_ylabel(name, rotation=0, ha='right', va='center', fontsize=10)
            band.tick_params(axis='x', labelbottom=False, length=0)
            for spine in band.spines.values():
                spine.set_visible(False)
        reference_band = fig.add_subplot(grid[6], sharex=axis)
        subtype_codes = np.asarray([SUBTYPE_CODES.index(value) for value in table.source_Subtype_mRNA])
        reference_band.imshow(subtype_codes[leaves][None, :], aspect='auto', interpolation='nearest',
                              extent=(0, 10*n, 0, 1), cmap=ListedColormap(SUBTYPE_COLORS), vmin=-.5, vmax=3.5)
        reference_band.set_yticks([])
        reference_band.set_ylabel('Published subtype', rotation=0, ha='right', va='center', fontsize=10, weight='bold')
        reference_band.set_xticks(5 + 10*np.arange(n), ids[leaves], fontsize=10)
        reference_band.tick_params(axis='x', length=0, pad=7)
        for x, source_index in enumerate(leaves):
            code = table.source_Subtype_mRNA.iloc[source_index]
            reference_band.text(5 + 10*x, .5, SUBTYPE_NAMES[SUBTYPE_CODES.index(code)],
                                ha='center', va='center', fontsize=8.5,
                                color='white' if code == 'Basal' else '#162336', weight='bold')
            if x:
                reference_band.axvline(10*x, color='white', linewidth=.8)
        for spine in reference_band.spines.values():
            spine.set_visible(False)
        reference_band.set_xlabel('Tree leaf order only; unrestricted MAP and feature baselines do not use this tree',
                                  fontsize=10, labelpad=13)
        handles = [Patch(facecolor=colors[i], label=f'Full MAP F{i} (n={len(block)})')
                   for i, block in enumerate(metadata['full']['MAP_clusters'])]
        handles += [plt.Line2D([0], [0], marker='D', color='none', markerfacecolor='white', markeredgecolor='black',
                              label='Full MAP block, only when a clade'),
                    plt.Line2D([0], [0], marker='o', color='none', markerfacecolor='none', markeredgecolor='black',
                              label='Restricted MAP block')]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.56, .925), ncol=3, frameon=False, fontsize=10)
        valid_cut = all(mask in masks for mask in full_cut)
        fig.suptitle('Original paper BRCA-11 — verified historical expression: full exact inference vs average-tree restriction\n'
                     f'Full MAP is a valid cut of this tree: {valid_cut}; cluster colours matched for display only',
                     fontsize=13, y=.988)
        fig.legend(handles=[Patch(facecolor=c, label=name) for c, name in zip(SUBTYPE_COLORS, SUBTYPE_NAMES)],
                   title='External subtype annotation (separate palette)', loc='lower center',
                   bbox_to_anchor=(.55, .035), ncol=4, frameon=False, fontsize=10, title_fontsize=10)
        fig.text(.17, .018, 'Source: GDC / Thorsson et al. (2018), TCGASubtype.20170308.tsv; exact RNA-aliquot matches, 11/11.',
                 fontsize=9, color='#526173')
        fig.subplots_adjust(left=.17, right=.99, top=.81, bottom=.18, hspace=.1)
        output.parent.mkdir(parents=True, exist_ok=True)
        try:
            for extension in ('png', 'svg', 'pdf'):
                fig.savefig(output.with_suffix('.' + extension), dpi=240, facecolor='white', bbox_inches='tight')
        finally:
            plt.close(fig)
    ordered = table.iloc[leaves].copy()
    ordered.insert(0, 'leaf_position', np.arange(1, n + 1))
    ordered.to_csv(output.with_name(output.stem + '_data.csv'), index=False)
    verification = {
        'figure': '5', 'n_samples': n, 'unique_exact_aliquot_annotations': metadata['unique_exact_aliquot_annotations'],
        'leaf_order': ids[leaves].tolist(), 'displayed_subtypes': ordered.reference_subtype.tolist(),
        'hierarchy_method': 'average', 'full_MAP_is_tree_cut': valid_cut,
        'inference_refitted': True, 'raw_data_recomputed': True,
        'cached_original_results_used_as_input': False,
        'annotations_used_for_fitting_or_K_selection': False,
        'settings': metadata['settings'], 'source_sha256': metadata['source_sha256'],
        'preparation_artifact_sha256': metadata['artifact_sha256'],
        'caveats': metadata['caveats'],
        'outputs': [str(output.with_suffix('.' + extension).relative_to(root))
                    if output.is_relative_to(root) else str(output.with_suffix('.' + extension))
                    for extension in ('png', 'svg', 'pdf')],
    }
    _write_json(output.with_name(output.stem + '_verification.json'), verification)
    return verification


def prepare_cli(argv=None):
    parser = argparse.ArgumentParser(description='Prepare only the verified raw-data numerical inputs needed by 5.')
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, default=PREPARED_DIR)
    args = parser.parse_args(argv)
    result = prepare_brca(args.project_root, args.output_dir)
    print(json.dumps({'n_samples': result['n_samples'], 'full': result['full'],
                      'leaf_order': result['leaf_order'], 'output_dir': str(args.output_dir)}, indent=2))


def figure_cli(argv=None):
    parser = argparse.ArgumentParser(description='Render the selected original BRCA-11 subtype comparison, 5.')
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    parser.add_argument('--output', type=Path, default=FIGURE_PATH)
    parser.add_argument('--prepared-dir', type=Path, default=PREPARED_DIR)
    args = parser.parse_args(argv)
    print(json.dumps(render_5(args.project_root, args.output, args.prepared_dir), indent=2, allow_nan=False))
