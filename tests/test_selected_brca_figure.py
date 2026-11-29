"""5 can be rebuilt from raw sources, without the historical results cache."""
from copy import deepcopy
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from clustering_reproduction.figures import brca

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / brca.SOURCE_DIR
EXPECTED_LEAVES = ['d6fa', 'c532', '7b57', '200e', '74ca', '62da', '73ac', '28a2', 'a8f5', '6a88', '0232']


@pytest.fixture(scope='module')
def rebuilt(tmp_path_factory):
    # Only resources are visible: no config, figure, original arrays or old results.
    root = tmp_path_factory.mktemp('brca-5-raw-only')
    (root / 'resources').symlink_to(ROOT / 'resources', target_is_directory=True)
    before = plt.get_fignums()
    metadata = brca.prepare_brca(root)
    assert plt.get_fignums() == before
    return root, metadata


def test_raw_only_rebuild_preserves_selected_numerics(rebuilt):
    root, metadata = rebuilt
    assert metadata['original_files_verified'] and len(metadata['original_files_verified']) == 11
    assert metadata['raw_expression_shape'] == [11, 60483]
    assert metadata['selected_feature_shape'] == [11, 3000]
    assert metadata['cached_original_results_used_as_input'] is False
    assert metadata['annotations_used_for_fitting_or_K_selection'] is False
    assert metadata['full']['log_partition'] == pytest.approx(1598.264259903174, abs=1e-10)
    assert metadata['full']['MAP_log_energy'] == pytest.approx(1598.26425938171, abs=1e-10)
    assert metadata['leaf_order'] == EXPECTED_LEAVES
    assert metadata['average']['ordinary_K'] == 2
    assert metadata['average']['full_MAP_is_tree_cut'] is True
    for values in metadata['feature_baselines']['methods'].values():
        assert [row['k'] for row in values['candidates']] == list(range(2, 11))
    assert metadata['settings']['objective'] == 'within'
    assert metadata['settings']['temperature'] == 1
    arrays, table, _ = brca._load_prepared(root / brca.PREPARED_DIR)
    assert arrays['selected_feature_indices'].shape == (3000,)
    assert arrays['average_linkage'].shape == (10, 4)
    assert len(np.unique(arrays['selected_feature_indices'])) == 3000
    for row in table.to_dict('records'):
        sample = row['sample_id']
        is_basal = sample in {'a8f5', '6a88', '0232'}
        assert row['full_exact_MAP'] == (0 if sample == 'a8f5' else 1 if sample in {'6a88', '0232'} else 2)
        assert row['average_restricted_MAP'] == (1 if sample == 'a8f5' else 2 if sample in {'6a88', '0232'} else 0)
        assert row['average_ordinary_HCA'] == (0 if is_basal else 1)
        assert row['kmeans'] == (0 if is_basal else 1)
        assert row['knn_graph_spectral'] == (1 if is_basal or sample == 'c532' else 0)


@pytest.mark.parametrize('field', ['TCGA_case_id', 'TCGA_sample_id', 'TCGA_RNA_aliquot_id'])
def test_annotation_join_rejects_nonliteral_identity(field):
    mapping = json.loads((SOURCE / 'sample_mapping.json').read_text())
    with (SOURCE / 'subtypes/reference_labels_primary_2018.csv').open(newline='') as stream:
        reference = list(csv.DictReader(stream))
    original = deepcopy(reference)
    reference[0][field] += ' '
    with pytest.raises(ValueError, match='exact annotation identity mismatch'):
        brca.join_annotations(mapping, reference)
    # Input sequence does not dictate joins, and original source is never changed.
    joined = brca.join_annotations(mapping, list(reversed(original)))
    assert [r['paper_label'] for r in joined] == [r['label'] for r in mapping]


def test_annotation_join_rejects_duplicate_aliquot():
    mapping = json.loads((SOURCE / 'sample_mapping.json').read_text())
    with (SOURCE / 'subtypes/reference_labels_primary_2018.csv').open(newline='') as stream:
        reference = list(csv.DictReader(stream))
    reference[1]['TCGA_RNA_aliquot_id'] = reference[0]['TCGA_RNA_aliquot_id']
    with pytest.raises(ValueError, match='distinct exact RNA aliquot'):
        brca.join_annotations(mapping, reference)


def test_render_is_single_figure_with_preserved_annotations(rebuilt, monkeypatch):
    root, _ = rebuilt
    def no_refitting(*args, **kwargs):
        raise AssertionError('render must use numerical prep, not refit or load raw')
    monkeypatch.setattr(brca, 'fit_full', no_refitting)
    monkeypatch.setattr(brca, 'load_original', no_refitting)
    before = plt.get_fignums()
    verification = brca.render_1a(root)
    assert verification['figure'] == '1a'
    assert plt.get_fignums() == before
    output = root / brca.FIGURE_PATH
    assert set(p.name for p in output.parent.iterdir()) == {
        output.name, output.with_suffix('.svg').name, output.with_suffix('.pdf').name,
        output.stem + '_data.csv', output.stem + '_verification.json',
    }
    with Image.open(output) as image:
        image.verify()
    svg = output.with_suffix('.svg').read_text()
    assert 'External subtype annotation (separate palette)' in svg
    assert 'Original paper BRCA-11' not in svg
    assert 'Full MAP is a valid cut' not in svg
    assert 'exact RNA-aliquot matches' not in svg
    assert 'Tree leaf order only' not in svg
    table = pd.read_csv(output.with_name(output.stem + '_data.csv'), dtype={'sample_id': str})
    assert table.sample_id.tolist() == EXPECTED_LEAVES
    assert table.reference_subtype.tolist() == [
        'Luminal B', 'HER2-enriched', 'Luminal A', 'Luminal A', 'Luminal B',
        'Luminal A', 'Luminal A', 'Luminal A', 'Basal-like', 'Basal-like', 'Basal-like',
    ]
    assert verification['unique_exact_aliquot_annotations'] == 11
    assert verification['full_MAP_is_tree_cut'] is True
    assert verification['outputs'] == [str(brca.FIGURE_PATH.with_suffix('.' + ext)) for ext in ('png', 'svg', 'pdf')]


def test_prepared_corruption_is_rejected(rebuilt, tmp_path):
    root, _ = rebuilt
    source = root / brca.PREPARED_DIR
    (tmp_path / 'metrics.json').write_bytes((source / 'metrics.json').read_bytes())
    (tmp_path / 'arrays.npz').write_bytes((source / 'arrays.npz').read_bytes())
    (tmp_path / 'assignments.csv').write_bytes((source / 'assignments.csv').read_bytes() + b'\n')
    with pytest.raises(ValueError, match='checksum failed: assignments.csv'):
        brca._load_prepared(tmp_path)
