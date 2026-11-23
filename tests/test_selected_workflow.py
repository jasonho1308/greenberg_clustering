"""Contracts for the final figure selection and preserved numerical library."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np
import yaml

from greenberg_clustering import ClusterTrellis, TreeTrellis, fit_paper, preprocess_expression, perturb_and_map
from clustering_reproduction.figures.cli import FIGURE_IDS
from greenberg_clustering.large import fit_hierarchy
from greenberg_clustering.supports import hierarchical_tree, paired_atom_sparse

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_IDS = {'1', '2', '3', '4', '5', '6', '7', '8'}


def test_final_selection_is_exact_and_each_has_distinct_script_and_rule():
    selected = yaml.safe_load((ROOT / 'config/figures.yaml').read_text())['figures']
    assert set(selected) == EXPECTED_IDS == set(FIGURE_IDS)
    assert len({row['output'] for row in selected.values()}) == 8
    assert len({row['script'] for row in selected.values()}) == 8
    assert len({row['rule'] for row in selected.values()}) == 8
    for identifier, row in selected.items():
        assert row['rule'] == 'figure_' + identifier
        assert row['script'] == f'scripts/figures/figure_{identifier}.py'
        assert (ROOT / row['script']).is_file()
        assert row['output'] == f'results/paper/figure_{identifier}.png'
    assert 'Digitized published reference' in selected['2']['scope']


def test_paper_algorithm_sources_are_byte_identical_to_precleanup():
    records = json.loads((ROOT / 'config/preservation_sha256.json').read_text())['files']
    algorithms = ['core.py', 'large.py', 'supports.py', 'paper_model.py', 'feature_baselines.py']
    for name in algorithms:
        relative = ('reproduction/src/clustering_reproduction/' if name == 'feature_baselines.py' else 'src/greenberg_clustering/') + name
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == records[relative]


def test_public_numerical_algorithms_remain_callable_without_figure_generation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = np.array([[0., 2., -1.], [2., 0., -1.], [-1., -1., 0.]])
    model = fit_paper(scores)
    assert isinstance(model, ClusterTrellis)
    assert model.n_vertices == 7
    assert model.sample(2, seed=1)
    assert np.isfinite(model.pairwise_log_marginals()).all()
    restricted = fit_hierarchy(scores)
    assert restricted.n_items == 3
    assert isinstance(hierarchical_tree(scores, model._energies), TreeTrellis)
    assert isinstance(paired_atom_sparse(3, model._energies), ClusterTrellis)
    assert perturb_and_map(scores, n_samples=2, seed=1)
    prepared = preprocess_expression([[1., 2.], [3., 4.], [2., 7.]], top_genes=2)
    assert prepared.scores.shape == (3, 3)
    assert list(tmp_path.iterdir()) == []


def test_import_remains_independent_of_workflow_and_plotting(tmp_path):
    code = "import greenberg_clustering,sys; from greenberg_clustering import ClusterTrellis; assert not set(['matplotlib','pandas','snakemake','sklearn','requests']) & set(sys.modules); assert ClusterTrellis.from_pairwise([[0,1],[1,0]]).n_vertices==3"
    subprocess.run([sys.executable, '-c', code], cwd=tmp_path, check=True, capture_output=True, text=True)
