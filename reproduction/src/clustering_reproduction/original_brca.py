"""Original BRCA-11 experiment: verified historical files, not a new cohort.

Recompute raw-variance selection and log2 features, run the production library,
then compute full/restricted inference plus label-blind feature baselines.
Plotting is handled separately by the selected 5 script and rule.
"""
from __future__ import annotations

import argparse
import base64
import csv
import gzip
import hashlib
import html
import json
from pathlib import Path
import uuid

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import silhouette_score

from clustering_reproduction.full_inference_comparison import compare
from greenberg_clustering.paper_model import preprocess_expression

MANIFEST_SHA256 = 'b570543a3752f630a1ce7547bbc7c42937901cd19c831725869173f55f44d7eb'
MANIFEST_URL = 'https://raw.githubusercontent.com/NCI-GDC/gdc-docs/c56f810eb575c099722f46debc61760a2b653649/docs/Data/Release_Notes/GCv36_Manifests/TCGA-BRCA.tsv'
SOURCE_DIR = Path('resources/paper/original_tcga_brca11')
DEFAULT_SETTINGS = {'top_genes': 3000, 'epsilon': 1e-16, 'log_base': 2,
                    'graph_neighbors': 3, 'baseline_seed': 3353}


def load_original(data_dir):
    root = Path(data_dir)
    manifest_bytes = (root / 'official_retirement_manifest.tsv').read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != MANIFEST_SHA256:
        raise ValueError('official historical manifest hash does not match the independently verified pinned source')
    mapping = json.loads((root / 'sample_mapping.json').read_text())
    manifest = list(csv.DictReader(manifest_bytes.decode().splitlines(), delimiter='\t'))
    if len(mapping) != 11 or len({row['label'] for row in mapping}) != 11:
        raise ValueError('original experiment requires exactly eleven distinct paper labels')
    genes, arrays, checks = None, [], []
    for row in mapping:
        matches = [r for r in manifest if r['id'].startswith(row['label'])]
        if len(matches) != 1:
            raise ValueError('ambiguous historical file-prefix identity')
        official = matches[0]
        for field in ('id', 'filename', 'md5', 'size', 'case_ids', 'aliquot_ids', 'workflow_type'):
            if official[field] != str(row[field]):
                raise ValueError(f'historical identity mismatch: {row["label"]}, {field}')
        for field in ('id', 'case_ids', 'aliquot_ids'):
            if str(uuid.UUID(row[field])) != row[field]:
                raise ValueError('noncanonical historical UUID; source tokens must not be repaired')
        if Path(row['filename']).name != row['filename'] or row['workflow_type'] != 'HTSeq - FPKM-UQ':
            raise ValueError('unexpected historical filename or workflow')
        raw = root / 'raw' / row['filename']
        compressed = raw.read_bytes()
        if len(compressed) != int(row['size']) or hashlib.md5(compressed).hexdigest() != row['md5']:
            raise ValueError(f'original file failed official checksum/size: {row["label"]}')
        with gzip.open(raw, 'rt') as stream:
            records = [line.strip().split('\t') for line in stream if line.strip()]
        ids = [r[0] for r in records]
        if len(ids) != 60483 or len(set(ids)) != len(ids):
            raise ValueError('unexpected historical gene identifiers')
        if genes is None:
            genes = ids
        if ids != genes:
            raise ValueError('raw gene order does not align across original samples')
        arrays.append([float(r[1]) for r in records])
        checks.append({'label': row['label'], 'case_id': row['case_submitter_id'],
                       'file_id': row['id'], 'md5_verified': True, 'size_verified': True,
                       'sha256': hashlib.sha256(compressed).hexdigest()})
    return {'expression': np.asarray(arrays), 'labels': np.asarray([r['label'] for r in mapping]),
            'gene_ids': np.asarray(genes), 'mapping': mapping, 'file_checks': checks}


def load_settings(config):
    settings = dict(DEFAULT_SETTINGS)
    if config.exists():
        supplied = yaml.safe_load(config.read_text())
        if not isinstance(supplied, dict) or set(supplied) - set(settings):
            raise ValueError('unknown original-cohort settings')
        settings.update(supplied)
    return settings


def run(project, output_dir):
    project, output = Path(project).resolve(), Path(output_dir).resolve()
    loaded = load_original(project / SOURCE_DIR)
    settings = load_settings(project / 'config/original_brca.yaml')
    prepared = preprocess_expression(loaded['expression'], top_genes=settings['top_genes'],
                                     epsilon=settings['epsilon'], log_base=settings['log_base'])
    reference = list(csv.DictReader((project / 'resources/paper/figure2_scores.csv').open()))
    if len(reference) != 55 or len({(r['i'], r['j']) for r in reference}) != 55:
        raise ValueError('published reference must contain exactly 55 unique pairs')
    errors = []
    for row in reference:
        i, j = int(row['i']), int(row['j'])
        if not i < j or loaded['labels'][i] != row['patient_i'] or loaded['labels'][j] != row['patient_j']:
            raise ValueError('published pair identities do not align with raw expression')
        errors.append(float(prepared.scores[i, j]) - float(row['score']))
    errors = np.asarray(errors)
    if np.max(np.abs(errors)) > 0.0002:
        raise ValueError('the declared preprocessing does not reproduce the original published scores')
    provenance = {'input_kind': 'original historical HTSeq FPKM-UQ expression, official file identities and checksums verified',
                  'historical_paper_patients_confirmed': True, 'n_original_files_verified': len(loaded['file_checks']),
                  'manifest_url': MANIFEST_URL, 'manifest_sha256': MANIFEST_SHA256,
                  'expression_source': 'resources/paper/original_tcga_brca11/raw/',
                  'not_reconstructed_from_plot_scores': True, 'preprocessing': prepared.metadata,
                  'preprocessing_parameter_provenance': 'log base and epsilon empirically recovered, not author code',
                  'reference_scores_used_only_for_validation': True}
    result = compare(prepared.scores, loaded['labels'], output,
                     'Original paper BRCA-11 — verified historical expression', provenance,
                     features=prepared.log_expression, graph_neighbors=settings['graph_neighbors'],
                     baseline_seed=settings['baseline_seed'])
    expected = [{'a8f5'}, {'6a88', '0232'}, {'7b57', '73ac', '28a2', 'c532', '200e', '62da', '74ca', 'd6fa'}]
    if {frozenset(c) for c in result['full']['MAP_clusters']} != {frozenset(c) for c in expected}:
        raise AssertionError('original-data MAP does not match supplementary Section P')
    verification = {'original_files_verified': loaded['file_checks'],
                    'raw_expression_shape': list(loaded['expression'].shape),
                    'selected_feature_shape': list(prepared.log_expression.shape),
                    'pairwise_score_RMSE': float(np.sqrt(np.mean(errors**2))),
                    'pairwise_score_max_abs_error': float(np.max(np.abs(errors))),
                    'pairs_verified': len(reference), 'MAP_matches_published_appendix_P': True,
                    'settings': settings, 'feature_selection_indices': prepared.selected_indices.tolist()}
    (output / 'verification.json').write_text(json.dumps(verification, indent=2, allow_nan=False) + '\n')
    assignments = pd.read_csv(output / 'assignments.csv', dtype={'sample_id': str})
    cases = {r['label']: r['case_submitter_id'] for r in loaded['mapping']}
    assignments.insert(1, 'TCGA_case_id', assignments['sample_id'].map(cases))
    assignments.to_csv(output / 'assignments.csv', index=False)
    rows = []
    for column, name in [('full_exact_MAP', 'Full exact MAP'),
                         ('average_restricted_MAP', 'Average-tree restricted MAP'),
                         ('complete_restricted_MAP', 'Complete-tree restricted MAP'),
                         ('average_ordinary_HCA', 'Average HCA'),
                         ('complete_ordinary_HCA', 'Complete HCA'),
                         ('kmeans', 'K-means'), ('knn_graph_spectral', 'kNN-graph spectral')]:
        labels = assignments[column].to_numpy()
        sizes = sorted(assignments.groupby(column).size().astype(int).tolist(), reverse=True)
        distances = np.load(output / 'inference_arrays.npz', allow_pickle=False)['feature_distances']
        rows.append({'method': name, 'K': len(sizes), 'group_sizes': ' / '.join(map(str, sizes)),
                     'Euclidean_silhouette': float(silhouette_score(distances, labels, metric='precomputed'))})
    table = pd.DataFrame(rows)
    matched = result['feature_baselines']['methods']['kmeans'].get('matched_full_MAP_K')
    matched_note = 'Fixed-K candidate assignments are preserved in metrics.json and baseline_candidates.csv.'
    if matched is not None:
        matched_note = f'At fixed K={matched["k"]}, K-means/full-MAP agreement ARI is {matched["agreement_with_full_MAP_ARI"]:g}. '
        if matched['agreement_with_full_MAP_ARI'] == 1:
            matched_note += 'They coincide here: the selected-K difference concerns cluster-count selection, not an inability of K-means to isolate a8f5. '
        matched_note += 'Fixed-K candidate assignments and diagnostics are preserved in metrics.json and baseline_candidates.csv.'
    lines = ['# Original paper BRCA-11: freshly recomputed from verified expression', '',
             '**Input:** all eleven original historical HTSeq–FPKM-UQ files. Official file UUIDs, MD5s and byte sizes checked; not a newly selected cohort and not expression reconstructed from scores.', '',
             '**Preprocessing:** top 3,000 raw-variance genes from 60,483 rows, `log2(x + 1e-16)`, centered negative Euclidean affinities. Log base and epsilon are empirically recovered rather than author-code provenance.', '',
             f'**Validation:** 55 published affinities checked; maximum absolute error {verification["pairwise_score_max_abs_error"]:.8f}. Exact MAP matches supplementary Section P.', '',
             '## Method comparison', '', table.to_markdown(index=False, floatfmt='.4f'), '',
             'K for ordinary HCA, K-means and kNN-graph spectral was selected independently by maximum silhouette over K=2..10, all scored on the SAME Euclidean expression-feature distances. K-means and spectral assignment use fixed seeds, not MAP cluster labels. Spectral uses a binary undirected union 3-nearest-neighbour graph, excluding self-neighbours. Neither baseline is an author experiment.', '',
             'The MAP model chooses its own cluster count. Its likelihood is not optimized for silhouette. Agreement with its partition is not cancer-subtype accuracy. No verified molecular-subtype labels are supplied here; no biological accuracy or calibrated clinical confidence is claimed.', '',
             matched_note, '',
             '## Full exact MAP groups', '']
    lines += [f'- **F{i}:** ' + ', '.join(block) for i, block in enumerate(result['full']['MAP_clusters'])]
    lines += ['', '## Plots', '',
              'The dendrogram is a display scaffold. Full exact MAP and feature baselines are not constrained to its clades. Hollow circles mark restricted-MAP blocks; filled diamonds mark full-MAP blocks only when they are genuine clades. Branch height is shifted expression dissimilarity, not posterior probability. Cluster colours are matched for display only.', '']
    for method, values in result['comparisons'].items():
        lines += [f'- **{method} tree:** full MAP is a valid cut: {values["full_MAP_is_tree_cut"]}; floating-point estimate of retained full-model mass: {values["retained_full_mass"]:.10g}. A displayed 1 does not mean all partitions or rare-event probabilities agree.']
    lines += ['', '## Assignments', '', assignments.to_markdown(index=False), '']
    (output / 'report.md').write_text('\n'.join(lines))
    body = '<h1>Original BRCA-11: verified expression results</h1><pre style="white-space:pre-wrap">' + html.escape('\n'.join(line for line in lines if not line.startswith('!['))) + '</pre>'
    (output / 'report.html').write_text('<!doctype html><meta charset="utf-8"><title>Original BRCA-11 results</title><body style="font-family:system-ui;margin:24px">' + body + '</body>')
    return {'verification': {k: v for k, v in verification.items() if k not in ('original_files_verified', 'feature_selection_indices')},
            'method_summary': rows, 'metrics_path': str(output / 'metrics.json'),
            'report_path': str(output / 'report.html')}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path('.'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/original_brca11'))
    args = parser.parse_args(argv)
    print(json.dumps(run(args.project_root, args.output_dir), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
