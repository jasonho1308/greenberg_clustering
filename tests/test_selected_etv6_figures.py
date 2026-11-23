"""Selected ETV6 source-data contracts, no dependency on cached results."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
from PIL import Image
import pytest

from clustering_reproduction.experiments.etv6 import (
    WORKBOOK, WORKBOOK_SHA256, prepare_data, read_xlsx,
)
from clustering_reproduction.figures.etv6 import render_6

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt
    source_dir = tmp_path / 'resources/selected/etv6'
    source_dir.mkdir(parents=True)
    shutil.copy2(ROOT / 'resources/selected/etv6' / WORKBOOK, source_dir / WORKBOOK)
    # Data preparation must never render any figure.
    with monkeypatch.context() as patch:
        patch.setattr(plt, 'figure', lambda *a, **k: pytest.fail('prep rendered a figure'))
        verification = prepare_data(tmp_path)
    return tmp_path, verification


def test_source_hash_and_provenance():
    resource = ROOT / 'resources/selected/etv6'
    assert hashlib.sha256((resource / WORKBOOK).read_bytes()).hexdigest() == WORKBOOK_SHA256
    receipt = json.loads((resource / 'provenance.json').read_text())
    assert receipt['sha256'] == WORKBOOK_SHA256
    assert receipt['bytes'] == (resource / WORKBOOK).stat().st_size


def test_all_source_records_and_measurements(prepared):
    root, verification = prepared
    data = root / 'results/selected/etv6/data'
    coords = pd.read_csv(data / 'published_UMAP_all194.csv')
    drug = pd.read_csv(data / 'mercaptopurine_all_available.csv')
    assert len(coords) == coords.id.nunique() == 194
    assert Counter(coords.published_group) == {'C1': 118, 'C2': 76}
    assert len(drug) == drug.id.nunique() == 172
    assert Counter(drug.published_group) == {'C1': 102, 'C2': 70}
    assert drug.id.isin(coords.id).all()
    assert verification['normalized_LC50_medians'] == {'C1': 0.6221493, 'C2': 0.41314825}
    assert verification['reported_mercaptopurine_P'] == 1.307299e-7
    assert verification['UMAP_recomputed'] is False
    assert verification['Greenberg_model_run'] is False
    assert {path.name for path in data.iterdir()} == {
        'published_UMAP_all194.csv', 'mercaptopurine_all_available.csv',
        'MRD_source_headers_preserved.csv', 'source_verification.json',
        'prepared.npz', 'sample_metadata.csv', 'cohort.json',
    }


def test_source_feature_values_and_order_unchanged(prepared):
    root, _ = prepared
    data = root / 'results/selected/etv6/data'
    rows = dict(read_xlsx(root / 'resources/selected/etv6' / WORKBOOK)['Supp Figure 1'])
    columns = [column for column in rows[2] if column != 'A']
    gene_rows = [rows[index] for index in sorted(rows) if index >= 7]
    with np.load(data / 'prepared.npz', allow_pickle=False) as arrays:
        x = arrays['expression']
        assert x.shape == (194, 252)
        np.testing.assert_array_equal(arrays['sample_ids'], [rows[2][col] for col in columns])
        np.testing.assert_array_equal(arrays['labels'], [rows[3][col] for col in columns])
        np.testing.assert_array_equal(arrays['feature_ids'], [row['A'] for row in gene_rows])
        np.testing.assert_array_equal(x, [[float(row[col]) for row in gene_rows] for col in columns])
        np.testing.assert_allclose(x.mean(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(x.std(axis=0, ddof=1), 1, atol=1e-12)
    plan = json.loads((data / 'cohort.json').read_text())
    assert plan['hierarchies'] == ['average']
    assert plan['temperature'] == 1.0
    assert plan['baseline_K_candidates'] == list(range(2, 194))
    assert plan['feature_baseline_seed'] == 3353 and plan['graph_neighbors'] == 3
    assert plan['feature_selection_uses_source_C1_C2_labels'] is True
    assert not plan['full_exact_feasibility']['feasible_under_safety_limit']
    assert not (root / 'resources/subtypes').exists()


def test_6_renders_only_requested_figure_formats(prepared):
    root, _ = prepared
    output = root / 'render/6.png'
    render_6(root, output)
    with Image.open(output) as image:
        assert image.size == (3600, 2040)
    assert {p.name for p in output.parent.iterdir()} == {'6.png', '6.svg', '6.pdf'}
    assert '<svg' in output.with_suffix('.svg').read_text()
    assert output.with_suffix('.pdf').read_bytes().startswith(b'%PDF')


@pytest.mark.parametrize('name', ['figure_6.py', 'figure_7.py', 'prepare_etv6.py'])
def test_standalone_scripts_import_outside_project(name, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/figures' / name), '--help'],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--project-root' in result.stdout
    assert ('--stage' if name == 'prepare_etv6.py' else '--output') in result.stdout
