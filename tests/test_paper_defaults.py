"""Default paper model and orchestration must not revert to legacy settings."""
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest
from scipy.special import logsumexp
from greenberg_clustering import ClusterTrellis, correlation_log_energies


ROOT=Path(__file__).resolve().parents[1]


def test_appendix_signed_agreement_and_within_gibbs_differ_only_by_constant():
    scores=np.array([[0.,2.,-3.],[2.,0.,-.7],[-3.,-.7,0.]])
    partitions=[(7,),(1,6),(2,5),(4,3),(1,2,4)]
    energies=correlation_log_energies(scores)
    within=[]; agreement=[]
    for partition in partitions:
        same=lambda i,j: any(mask&(1<<i) and mask&(1<<j) for mask in partition)
        within.append(sum(scores[i,j] for i in range(3) for j in range(i+1,3) if same(i,j)))
        agreement.append(sum(max(scores[i,j],0.) if same(i,j) else max(-scores[i,j],0.)
                             for i in range(3) for j in range(i+1,3)))
        assert sum(energies[mask] for mask in partition)==pytest.approx(within[-1])
    np.testing.assert_allclose(np.array(agreement)-within,3.7)
    np.testing.assert_allclose(np.array(agreement)-logsumexp(agreement),np.array(within)-logsumexp(within))
    model=ClusterTrellis.from_pairwise(scores)
    for partition,value in zip(partitions,within):
        assert model.log_probability(partition)==pytest.approx(value-logsumexp(within))


def test_unqualified_snakemake_default_targets_exact_selected_figures():
    result=subprocess.run([sys.executable,'-m','snakemake','--dag','--cores','1'],cwd=ROOT,capture_output=True,text=True,check=True)
    labels = re.findall(r'label\s*=\s*"([^"\n]+)"', result.stdout)
    assert sorted(label for label in labels if label.startswith('figure_')) == [
        'figure_1a', 'figure_1b', 'figure_2', 'figure_3',
    ]
    assert not {'paper_figures', 'subtype_trees', 'tcga_all', 'full_inference_all',
                'discover', 'prepare_etv6_inference'} & set(labels)
    assert 'all' in labels
