"""The installable paper library must not contain project-specific code."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import greenberg_clustering
from greenberg_clustering.partition_utils import BatchedSubsetMAP
from clustering_reproduction.evaluation import BatchedSubsetMAP as ProjectAccelerator

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / 'src/greenberg_clustering'


def test_core_distribution_dependencies_and_module_boundary():
    metadata = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']
    assert metadata['dependencies'] == ['numpy>=1.24', 'scipy>=1.10']
    assert set(metadata['optional-dependencies']) == {'test'}
    assert 'scripts' not in metadata
    assert {p.name for p in LIBRARY.glob('*.py')} == {
        '__init__.py', 'core.py', 'large.py', 'paper_model.py', 'supports.py', 'partition_utils.py',
    }
    for name in ('original_brca', 'tree_visualization', 'figures', 'experiments', 'evaluation'):
        assert importlib.util.find_spec('greenberg_clustering.' + name) is None
    for path in LIBRARY.glob('*.py'):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith('clustering_reproduction')
            if isinstance(node, ast.Import):
                assert all(not entry.name.startswith('clustering_reproduction') for entry in node.names)


def test_project_package_is_separate_and_reuses_numeric_accelerator():
    metadata = tomllib.loads((ROOT / 'reproduction/pyproject.toml').read_text())['project']
    assert metadata['name'] == 'clustering-reproduction'
    assert 'greenberg-clustering>=0.3.0' in metadata['dependencies']
    assert (ROOT / 'reproduction/src/clustering_reproduction/original_brca.py').is_file()
    assert (ROOT / 'reproduction/src/clustering_reproduction/tree_visualization.py').is_file()
    assert ProjectAccelerator is BatchedSubsetMAP
    assert ProjectAccelerator.__module__ == 'greenberg_clustering.partition_utils'


def test_numerical_library_runs_without_project_or_optional_imports(tmp_path):
    code = '''import builtins
original = builtins.__import__
def no_project(name,*args,**kwargs):
    if name.split('.')[0] in {'clustering_reproduction','matplotlib','pandas','sklearn','snakemake','yaml','requests'}:
        raise ImportError('Blocked optional/project module: '+name)
    return original(name,*args,**kwargs)
builtins.__import__ = no_project
import numpy as np
from greenberg_clustering import fit_paper,preprocess_expression,perturb_and_map
from greenberg_clustering.large import fit_hierarchy
from greenberg_clustering.partition_utils import BatchedSubsetMAP
scores=np.array([[0.,2.,-1.],[2.,0.,-1.],[-1.,-1.,0.]])
m=fit_paper(scores)
assert m.map_clustering().clusters==((0,1),(2,))
assert m.sample(2,seed=1)
assert fit_hierarchy(scores).n_items==3
assert BatchedSubsetMAP(3).solve(m._energies)[0]==m.map_clustering().masks
assert len(perturb_and_map(scores,n_samples=2,seed=1))==2
assert preprocess_expression([[1.,2.],[3.,4.],[2.,7.]],top_genes=2).scores.shape==(3,3)
'''
    subprocess.run([sys.executable, '-c', code], cwd=tmp_path, check=True, text=True, capture_output=True)
    assert list(tmp_path.iterdir()) == []
