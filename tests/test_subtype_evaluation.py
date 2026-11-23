"""Synthetic fixtures exercise label blindness; these are not cancer results."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import pdist, squareform

from greenberg_clustering import ClusterTrellis
from clustering_reproduction.subtype_evaluation import (evaluate_dataset, label_metrics,
    load_data, prepare_scores, validate_settings, run)


def fixture_file(tmp_path,labels=None,**extra):
    rng=np.random.default_rng(9)
    x=rng.normal(size=(8,16))
    x[4:,:6]+=3
    data={'expression':x,'sample_ids':np.array([f'S{i}' for i in range(8)]),
          'feature_ids':np.array([f'F{i}' for i in range(16)]),
          'labels':np.array(['A']*4+['B']*4) if labels is None else np.asarray(labels)}
    data.update(extra)
    path=tmp_path/'input.npz'; np.savez_compressed(path,**data)
    return path


def test_prepare_uses_provider_scale_once_and_no_label_input():
    x=np.array([[1.,2.,8.],[1.,4.,1.],[1.,9.,2.]])
    features,scores,distances,selected=prepare_scores(x,2)
    expected=np.argsort(-x.var(axis=0),kind='stable')[:2]
    np.testing.assert_array_equal(selected,expected)
    np.testing.assert_array_equal(features,x[:,expected])
    d=pdist(x[:,expected])
    np.testing.assert_allclose(scores,squareform(d.mean()-d))
    np.testing.assert_allclose(distances,squareform(d))
    np.testing.assert_array_equal(np.diag(scores),0)
    assert abs(scores[np.triu_indices(3,1)].mean())<1e-10


def test_linear_intensity_feature_selection_precedes_exactly_one_log():
    x=np.array([[100.,.01],[101.,1.],[10000.,20.]])
    features,scores,_,selected=prepare_scores(x,1,input_scale='linear_intensity')
    np.testing.assert_array_equal(selected,[0])
    np.testing.assert_allclose(features,np.log(x[:,[0]]+1e-8))
    distances=pdist(np.log(x[:,[0]]+1e-8))
    np.testing.assert_allclose(scores,squareform(distances.mean()-distances))
    with pytest.raises(ValueError,match='nonnegative'):
        prepare_scores(-x,1,input_scale='linear_intensity')
    with pytest.raises(ValueError,match='input_scale'):
        prepare_scores(x,1,input_scale='guess')


@pytest.mark.parametrize('raw',[{'top_features':0},{'seed':True},{'k_max':1},
    {'exact_subset_size':13},{'exact_subset_repeats':0},{'stability_fraction':1.1},
    {'temperatures':[0.]},{'temperatures':[True]},{'temperatures':[1.,1.]},
    {'hierarchies':['ward']},{'reference_temperature':3.}])
def test_invalid_protocol_is_rejected(raw):
    with pytest.raises(ValueError): validate_settings(raw)


def test_identity_validation_does_not_invent_patients(tmp_path):
    path=fixture_file(tmp_path)
    assert 'patient_ids' not in load_data(path)
    path=fixture_file(tmp_path,sample_ids=np.array(['same']*8))
    with pytest.raises(ValueError,match='duplicate'): load_data(path)
    path=fixture_file(tmp_path,patient_ids=np.array(['same']*8))
    with pytest.raises(ValueError,match='patient'): load_data(path)


def test_external_metrics_are_partition_label_invariant():
    truth=np.array(['A','A','B','B'])
    result=label_metrics(truth,np.array([9,9,1,1]))
    assert result['ari']==result['nmi']==1
    assert result['pairwise_brier']==0
    assert label_metrics(np.array(['A']*4),np.array([1,1,2,2]))['ari'] is None


def test_end_to_end_and_label_permutation_do_not_change_any_fit(tmp_path):
    path=fixture_file(tmp_path)
    settings=validate_settings({'top_features':8,'k_max':4,'n_init':2,
        'temperatures':[1.],'hierarchies':['average','complete'],
        'exact_subset_repeats':2,'exact_subset_size':6,'stability_repeats':1})
    out=tmp_path/'result'
    summary,table,subsets=evaluate_dataset(path,settings,out,metadata={'source':'SYNTHETIC TEST FIXTURE'})
    assert summary['patient_ids_available'] is False
    assert summary['n_samples']==8
    assert len(table)==5 and len(subsets)==12
    assert not any(out.glob("*.png"))  # Unselected benchmark plots were removed.
    arrays=np.load(out/'model_arrays.npz',allow_pickle=False)
    subset=np.load(out/'exact_subset_arrays.npz',allow_pickle=False)
    assert subset['indices'].shape==(2,6)
    assert subset['exact_pairs'].shape==(2,6,6)
    original=np.load(path,allow_pickle=False)['expression']
    for index,actual in zip(subset['indices'],subset['exact_pairs']):
        _,scores,_,_=prepare_scores(original[index],8)
        np.testing.assert_allclose(ClusterTrellis.from_pairwise(scores).pairwise_marginals(),actual)
    permutation=np.array(['B','A','B','A','B','A','B','A'])
    path=fixture_file(tmp_path,labels=permutation)
    other=tmp_path/'permuted'
    evaluate_dataset(path,settings,other)
    first=pd.read_csv(out/'assignments.csv'); second=pd.read_csv(other/'assignments.csv')
    for column in first.columns:
        if column!='source_subtype':
            np.testing.assert_array_equal(first[column],second[column])
    other_arrays=np.load(other/'model_arrays.npz',allow_pickle=False)
    assert arrays.files==other_arrays.files
    for key in arrays.files:
        np.testing.assert_array_equal(arrays[key],other_arrays[key])
    assert json.loads((out/'metrics.json').read_text())['objective'].startswith('within-only')


def test_report_runner_produces_portable_html(tmp_path):
    import yaml
    path=fixture_file(tmp_path)
    metadata=tmp_path/'metadata.json'
    metadata.write_text(json.dumps({'kind':'SYNTHETIC FIXTURE, not cancer data'}))
    config=tmp_path/'config.yaml'
    config.write_text(yaml.safe_dump({'datasets':{'fixture':{'prepared':str(path),'metadata':str(metadata),'input_scale':'provider_log'}},
        'settings':{'top_features':8,'k_max':3,'n_init':1,'temperatures':[1.],
        'hierarchies':['average'],'exact_subset_repeats':1,'exact_subset_size':6,'stability_repeats':0}}))
    result=run(config,tmp_path/'report')
    assert result['fixture']['n_samples']==8
    text=(tmp_path/'report/report.html').read_text()
    assert 'data:image/png;base64,' not in text
    assert not any((tmp_path/'report').rglob('*.png'))
    assert 'not a trained classifier' in text
    assert pd.read_csv(tmp_path/'report/fixture/stability.csv').empty
