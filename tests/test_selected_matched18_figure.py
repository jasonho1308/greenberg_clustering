"""Contract tests for Figure 1B; never launch the exponential n=18 fit."""
import importlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from clustering_reproduction.experiments.matched18 import (
    DESIGN, SOURCE, RESULT, PREPARE_OUTPUTS, INFERENCE_OUTPUTS,
    validate_design, verify_inference,
)

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_matching_preserves_source_values_and_solver_only_certifies_cost():
    arrays, report = validate_design(ROOT)
    assert report['status'] == 'PASS'
    assert report['matching_optimization']['mip_gap'] == 0
    assert not report['matching_optimization']['solver_identities_used']
    assert report['source_feature_label_conditioning']
    plan = json.loads((ROOT / DESIGN / 'analysis_plan.json').read_text())
    assert arrays['sample_ids'].tolist() == plan['selected_IDs']
    with np.load(ROOT / SOURCE / 'prepared.npz', allow_pickle=False) as source:
        np.testing.assert_array_equal(arrays['expression'], source['expression'][arrays['source_indices']])
        np.testing.assert_array_equal(arrays['labels'], source['labels'][arrays['source_indices']])
    assert arrays['expression'].shape == (18, 252)


def test_no_graph_or_files_on_import(tmp_path):
    code = """
from pathlib import Path
import matplotlib.pyplot as plt
before = set(Path('.').rglob('*'))
import clustering_reproduction.experiments.matched18
import clustering_reproduction.figures.matched18
assert plt.get_fignums() == []
assert set(Path('.').rglob('*')) == before
"""
    subprocess.run([sys.executable, '-c', code], cwd=tmp_path, check=True, capture_output=True, text=True)


def test_all_numerical_outputs_are_declared_without_graphs():
    rules = (ROOT / 'workflow/rules/figures_matched18.smk').read_text()
    for name in PREPARE_OUTPUTS + INFERENCE_OUTPUTS:
        assert name in rules
        assert Path(name).suffix not in ('.png', '.svg', '.pdf')
    assert 'rule figure_1b:' in rules
    assert 'rule prepare_matched18:' in rules and 'rule infer_matched18:' in rules


def test_fresh_inference_matches_historical_results():
    if not (ROOT / RESULT / 'metrics.json').exists():
        pytest.skip('run prepare_matched18 and infer_matched18 first')
    result = verify_inference(ROOT)
    assert result['all_selected_assignments_identical']
    assert result['average_leaforder_matches_original']
    assert result['all_full_pairwise_log_posteriors_independently_recomputed']


def test_standalone_renderer_writes_only_selected_formats(tmp_path):
    if not (ROOT / RESULT / 'inference_verification.json').exists():
        pytest.skip('run prepare_matched18 and infer_matched18 first')
    output = tmp_path / 'figure_1b.png'
    command = [sys.executable, str(ROOT / 'scripts/figures/figure_1b.py'), '--project-root', str(ROOT), '--output', str(output)]
    process = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    result = json.loads(process.stdout)
    assert result['n_patients'] == 18 and result['tree_support_checked']
    assert {p.name for p in tmp_path.iterdir()} == {'figure_1b.png', 'figure_1b.svg', 'figure_1b.pdf'}
    text = [''.join(t.itertext()) for t in ET.parse(output.with_suffix('.svg')).iter('{http://www.w3.org/2000/svg}text')]
    ids = json.loads((ROOT / DESIGN / 'analysis_plan.json').read_text())['selected_IDs']
    assert all(text.count(sid) == 1 for sid in ids)
    assert 'Normalized mercaptopurine LC50' in text
    assert not any(t.startswith(('ETV6::RUNX1 B-ALL:', 'Full MAP is a valid cut', 'Selection:',
                                 'C1/C2 labels define', 'The 252 source genes', 'Dendrogram is display',
                                 'LC50 is an ex vivo')) for t in text)
    assert output.stat().st_size > 100_000
