"""Use only the installed library wheel in an independent Pixi project."""
import importlib.metadata
import importlib.util
import json
from pathlib import Path

import numpy as np
import greenberg_clustering
from greenberg_clustering import fit_paper, preprocess_expression, perturb_and_map
from greenberg_clustering.large import fit_hierarchy
from greenberg_clustering.partition_utils import BatchedSubsetMAP
from greenberg_clustering.supports import paired_atom_sparse

# No reproduction project or plotting stack is installed in this environment.
for name in ('clustering_reproduction', 'matplotlib', 'pandas', 'sklearn', 'snakemake', 'yaml', 'requests'):
    assert importlib.util.find_spec(name) is None, name
module_path = Path(greenberg_clustering.__file__).resolve()
assert 'site-packages' in str(module_path)
assert '/src/greenberg_clustering/' not in str(module_path)
scores = np.array([[0., 2., -1.], [2., 0., -1.], [-1., -1., 0.]])
model = fit_paper(scores)
assert model.map_clustering().clusters == ((0, 1), (2,))
assert model.sample(2, seed=1)
assert np.isfinite(model.pairwise_log_marginals()).all()
assert fit_hierarchy(scores).n_items == 3
assert paired_atom_sparse(3, model._energies).n_items == 3
assert BatchedSubsetMAP(3).solve(model._energies)[0] == model.map_clustering().masks
assert len(perturb_and_map(scores, n_samples=2, seed=1)) == 2
assert preprocess_expression([[1., 2.], [3., 4.], [2., 7.]], top_genes=2).scores.shape == (3, 3)
print(json.dumps({'status': 'PASS', 'installed_library': str(module_path),
                  'version': greenberg_clustering.__version__,
                  'required_dependencies': importlib.metadata.requires('greenberg-clustering'),
                  'log_partition': model.log_partition,
                  'MAP_clusters': model.map_clustering().clusters,
                  'reproduction_and_plotting_packages_installed': False}, indent=2))
