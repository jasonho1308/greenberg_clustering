"""Recheck the recovered paper cohort. Run from the project's Pixi environment."""
from pathlib import Path
import csv
import gzip
import hashlib
import json

import numpy as np
from scipy.spatial.distance import pdist, squareform
from greenberg_clustering.paper_model import fit_paper


def verify():
    root = Path(__file__).resolve().parent
    mapping = json.loads((root / 'sample_mapping.json').read_text())
    manifest = list(csv.DictReader((root / 'official_retirement_manifest.tsv').open(), delimiter='\t'))
    bundle = np.load(root / 'original_brca11_expression.npz', allow_pickle=False)
    labels = bundle['labels'].tolist()
    assert len(mapping) == len(labels) == len(set(labels)) == 11
    by_label = {row['label']: row for row in mapping}
    assert set(by_label) == set(labels)
    arrays, genes = [], None
    for label in labels:
        row = by_label[label]
        matches = [r for r in manifest if r['id'].startswith(label)]
        assert len(matches) == 1, ('ambiguous label', label)
        for field in ('id', 'filename', 'md5', 'size', 'case_ids', 'aliquot_ids', 'workflow_type'):
            assert matches[0][field] == str(row[field]), (label, field)
        raw = root / 'raw' / row['filename']
        data = raw.read_bytes()
        assert len(data) == int(row['size']), ('size', label)
        assert hashlib.md5(data).hexdigest() == row['md5'], ('checksum', label)
        with gzip.open(raw, 'rt') as stream:
            records = [line.strip().split('\t') for line in stream if line.strip()]
        ids = [record[0] for record in records]
        assert len(ids) == len(set(ids)) == 60483
        if genes is None:
            genes = ids
        assert ids == genes
        arrays.append([float(record[1]) for record in records])
    expression = np.asarray(arrays)
    assert expression.shape == (11, 60483)
    np.testing.assert_array_equal(expression, bundle['expression'])
    np.testing.assert_array_equal(np.asarray(genes), bundle['gene_ids'])
    selected = np.argsort(-expression.var(axis=0, ddof=0), kind='stable')[:3000]
    log_expression = np.log2(expression[:, selected] + 1e-16)
    distances = pdist(log_expression, metric='euclidean')
    scores = squareform(distances.mean() - distances)
    np.testing.assert_array_equal(selected, bundle['selected_indices'])
    np.testing.assert_allclose(log_expression, bundle['log2_expression'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(scores, bundle['pairwise_scores'], rtol=0, atol=1e-10)
    reference = list(csv.DictReader((root / 'published_55pairs.csv').open()))
    assert len(reference) == 55
    errors, rounded_matches = [], 0
    for row in reference:
        i, j = int(row['i']), int(row['j'])
        assert labels[i] == row['patient_i'] and labels[j] == row['patient_j'] and i < j
        expected = float(row['score'])
        errors.append(float(scores[i, j]) - expected)
        rounded_matches += round(float(scores[i, j]), 1) == round(expected, 1)
    assert max(map(abs, errors)) < 0.0002 and rounded_matches == 55
    model = fit_paper(scores)
    clusters = [[labels[i] for i in c] for c in model.map_clustering().clusters]
    expected_clusters = [{'a8f5'}, {'6a88', '0232'},
                         {'7b57', '73ac', '28a2', 'c532', '200e', '62da', '74ca', 'd6fa'}]
    assert {frozenset(c) for c in clusters} == {frozenset(c) for c in expected_clusters}
    np.testing.assert_allclose(model.pairwise_log_marginals(), bundle['pairwise_log_marginals'], rtol=0, atol=1e-9)
    return {'verified_original_files': len(labels), 'expression_shape': list(expression.shape),
            'score_RMSE': float(np.sqrt(np.mean(np.square(errors)))),
            'score_max_abs_error': max(map(abs, errors)), 'one_decimal_matches': rounded_matches,
            'MAP_clusters': clusters, 'MAP_matches_published_appendix': True}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
