"""Exact small-cohort inference and explicit large-cohort resource rejection."""
import json
import numpy as np
import pandas as pd
import pytest

from greenberg_clustering import ClusterTrellis
from clustering_reproduction.full_inference_comparison import (feasibility,fit_full,
    restricted_log_pairs,aligned_display_labels,compare)
from greenberg_clustering.large import fit_hierarchy


SCORES=np.array([[0.,2.,-1.,-1.],[2.,0.,-1.,-1.],[-1.,-1.,0.,2.],[-1.,-1.,2.,0.]])


def test_large_request_is_rejected_before_exponential_construction(monkeypatch):
    def forbidden(*args,**kwargs): raise AssertionError('exponential construction must not be called')
    monkeypatch.setattr(ClusterTrellis,'from_pairwise',forbidden)
    with pytest.raises(ValueError,match='before exponential allocation'):
        fit_full(np.zeros((330,330)))
    status=feasibility(330)
    assert status['feasible_under_safety_limit'] is False
    assert status['exact_full_trellis_executed'] is False
    assert int(status['one_float64_table_bytes'])==8*2**330


def test_full_model_really_includes_non_tree_clusters():
    full=fit_full(SCORES); tree=fit_hierarchy(SCORES)
    assert full.n_vertices==15 and tree.n_vertices==7
    assert np.isfinite(full.log_energy(5))
    assert tree.log_energy(5)==-np.inf
    assert np.isfinite(full.log_probability((5,10)))
    assert tree.log_probability((5,10))==-np.inf


def test_log_pair_export_does_not_log_underflowed_zeros():
    scores=np.array([[0.,-1000.],[-1000.,0.]])
    tree=fit_hierarchy(scores)
    assert tree.pairwise_marginals()[0,1]==0
    assert restricted_log_pairs(tree)[0,1]==pytest.approx(-1000)


def test_colour_alignment_changes_display_not_partitions():
    reference=np.array([0,0,1,1]); other=np.array([9,9,4,4])
    aligned=aligned_display_labels(other,reference)
    np.testing.assert_array_equal(aligned,reference)
    np.testing.assert_array_equal(other,[9,9,4,4])


def test_complete_small_comparison_outputs_are_numerical(tmp_path):
    ids=np.array(['A','B','C','D'])
    result=compare(SCORES,ids,tmp_path,'SYNTHETIC TEST',{'kind':'synthetic fixture, not clinical data'})
    assert result['full_exact_executed'] is True
    assert result['ground_truth_subtypes_available'] is False
    assert result['full_trellis_graph']['nonempty_vertices']==15
    assert result['full_trellis_graph']['edges']==28
    assert result['full']['MAP_clusters']==[['A','B'],['C','D']]
    matrices=np.load(tmp_path/'inference_arrays.npz',allow_pickle=False)
    np.testing.assert_allclose(matrices['full_probabilities'],fit_full(SCORES).pairwise_marginals())
    assert all(result['comparisons'][method]['retained_full_mass']<=1 for method in ['average','complete'])
    assert not any(tmp_path.glob('*.png'))
    assert not any(tmp_path.glob('*.svg'))
    assert not any(tmp_path.glob('*.pdf'))  # Comparisons are numerical; selected figures have separate rules.
    assert len(pd.read_csv(tmp_path/'assignments.csv'))==4
    assert json.loads((tmp_path/'metrics.json').read_text())['n_samples']==4


def test_full_map_is_not_forced_into_a_dendrogram_clade(tmp_path):
    scores=np.array([[0.,5.,4.,-10.],[5.,0.,-10.,4.],[4.,-10.,0.,-10.],[-10.,4.,-10.,0.]])
    result=compare(scores,np.array(['A','B','C','D']),tmp_path,'NONCLADE SYNTHETIC TEST',{'kind':'synthetic'})
    assert result['full']['MAP_clusters']==[['A','C'],['B','D']]
    assert result['full']['MAP_log_energy']==8
    assert not result['comparisons']['average']['full_MAP_is_tree_cut']
    assert not result['comparisons']['complete']['full_MAP_is_tree_cut']
