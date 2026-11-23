"""Regression targets transcribed/extracted independently from paper Figures 2/4/5."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
import yaml

from greenberg_clustering import ClusterTrellis
from clustering_reproduction.reproduction import load_scores, upper_matrix

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'resources/paper/published_figures.json'
SCORES = ROOT / 'resources/paper/figure2_scores.csv'


def test_all_published_pairs_recomputed_without_reference_substitution():
    source, frame, scores = load_scores(SOURCE, SCORES)
    model = ClusterTrellis.from_pairwise(scores)
    logs = model.pairwise_log_marginals()
    np.testing.assert_allclose(ClusterTrellis.from_pairwise(scores).pairwise_log_marginals(), logs)
    actual = logs[frame.i,frame.j]
    assert len(frame) == 55
    assert np.max(np.abs(actual-frame.published_log_pair_reference)) < .002
    reference = upper_matrix(source['reference_log_pair_upper_rows'])
    assert np.max(np.abs(logs-reference)) < .051
    # This validates the full numerical matrix, not just one highlighted pair.
    np.testing.assert_array_equal(np.round(actual,1), reference[frame.i,frame.j])
    expected = {frozenset(['a8f5']), frozenset(['6a88','0232']),
                frozenset(['7b57','73ac','28a2','c532','200e','62da','74ca','d6fa'])}
    assert {frozenset(source['labels'][i] for i in block) for block in model.map_clustering().clusters} == expected


@pytest.mark.parametrize('weight', [-1000., -10., 0., 10.])
def test_log_pair_marginal_never_takes_log_of_underflowed_probability(weight):
    model = ClusterTrellis.from_pairwise([[0.,weight],[weight,0.]])
    expected = float(-np.logaddexp(0.,-weight))
    assert model.together_log_marginal(3) == pytest.approx(expected)
    assert model.pairwise_log_marginals()[0,1] == pytest.approx(expected)
    np.testing.assert_array_equal(np.diag(model.pairwise_log_marginals()),0)
    if weight == -1000:
        assert model.pairwise_marginals()[0,1] == 0.
        assert np.isfinite(model.pairwise_log_marginals()[0,1])


def test_log_marginal_handles_forbidden_event_sparse_and_empty():
    model = ClusterTrellis.sparse(2,{1:0.,2:0.,3:-np.inf})
    assert model.together_log_marginal(3) == -np.inf
    assert model.pairwise_log_marginals()[0,1] == -np.inf
    assert ClusterTrellis([0.]).pairwise_log_marginals().shape == (0,0)
    with pytest.raises(ValueError): model.together_log_marginal(0)


def test_removed_model_cannot_be_selected():
    _,frame,scores = load_scores(SOURCE,SCORES)
    with pytest.raises(TypeError,match="objective"):
        ClusterTrellis.from_pairwise(scores,objective="within-minus-across")


def test_source_pair_identity_and_completeness_are_strict(tmp_path):
    frame = pd.read_csv(SCORES)
    path = tmp_path/'bad.csv'
    frame.iloc[:-1].to_csv(path,index=False)
    with pytest.raises(ValueError,match='missing/duplicate'):
        load_scores(SOURCE,path)
    frame.loc[0,'patient_i'] = 'not_an_original_label'
    frame.to_csv(path,index=False)
    with pytest.raises(ValueError,match='identity'):
        load_scores(SOURCE,path)


