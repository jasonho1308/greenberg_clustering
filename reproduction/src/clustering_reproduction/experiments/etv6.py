"""Workbook preparation and label-blind all-194 ETV6 numerical comparison.

Source genes were selected using published C1/C2 labels; this is
label-conditioned reclustering, not independent subgroup discovery.
No figure rendering or complete-linkage fitting is performed here.
"""
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile
from collections import Counter
import xml.etree.ElementTree as ET
import csv
import hashlib
import json
import platform
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.cluster.hierarchy import cut_tree, leaves_list
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from threadpoolctl import threadpool_limits
from greenberg_clustering.large import fit_hierarchy
from greenberg_clustering.partition_utils import partition_labels
from clustering_reproduction.feature_baselines import feature_baselines
from clustering_reproduction.full_inference_comparison import feasibility
from clustering_reproduction.tree_visualization import hierarchy_geometry

WORKBOOK = '41467_2025_56229_MOESM6_ESM.xlsx'
WORKBOOK_SHA256 = 'f476e2a92198426592da7529544679e150d07b90e8f84db0a2ba1555236c4b4e'
NS = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
RNS = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'

def read_xlsx(path):
    # Read-only parsing of OOXML to avoid installing a package into any environment.
    with ZipFile(path) as z:
        strings=[''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        rels={r.attrib['Id']:r.attrib['Target'] for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
        book=ET.fromstring(z.read('xl/workbook.xml'))
        sheets={}
        for s in book.find('s:sheets',NS):
            target=rels[s.attrib['{'+RNS+'}id']]
            target=target.lstrip('/') if target.startswith('/') else 'xl/'+target
            result=[]
            for row in ET.fromstring(z.read(target)).findall('s:sheetData/s:row',NS):
                vals={}
                for cell in row:
                    value=cell.find('s:v',NS)
                    if value is None:continue
                    t=cell.attrib.get('t')
                    v=strings[int(value.text)] if t=='s' else value.text
                    col=''.join(c for c in cell.attrib['r'] if c.isalpha())
                    vals[col]=v
                result.append((int(row.attrib['r']),vals))
            sheets[s.attrib['name']]=result
        return sheets

def clean(obj):
    if isinstance(obj,dict):return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):return [clean(v) for v in obj]
    if isinstance(obj,np.ndarray):return obj.tolist()
    if isinstance(obj,np.generic):return obj.item()
    return obj

def save_json(path,value):path.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+'\n')

def prepare_data(project_root):
    """Extract every source row without overwriting the matched-18 resources."""
    root = Path(project_root)
    SOURCE = root / 'resources/selected/etv6' / WORKBOOK
    OUT = root / 'results/selected/etv6/data'
    OUT.mkdir(parents=True, exist_ok=True)
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == WORKBOOK_SHA256
    sheets=read_xlsx(SOURCE)
    coords=[{'id':r['A'],'UMAP_1':float(r['B']),'UMAP_2':float(r['C']),'published_group':r['D']} for rn,r in sheets['Figure 1'] if rn>=3 and r.get('D') in ['C1','C2'] and r.get('A')]
    assert len(coords)==len({r['id'] for r in coords})==194
    assert Counter(r['published_group'] for r in coords)=={'C1':118,'C2':76}
    byid={r['id']:r for r in coords}
    drug=[]
    for rn,r in sheets['Figure 3']:
        if rn<4 or r.get('N') not in ['C1','C2'] or not r.get('J'):continue
        assert r['J'] in byid and byid[r['J']]['published_group']==r['N']
        value=r.get('K')
        if value in [None,'NA','N/A','']:continue
        drug.append({'id':r['J'],'published_group':r['N'],'mercaptopurine_normalized_LC50':float(value)})
    assert len({r['id'] for r in drug})==len(drug)
    assert all(np.isfinite(r['mercaptopurine_normalized_LC50']) for r in drug)
    drug_p=float(next(r['H'] for rn,r in sheets['Figure 3'] if r.get('F')=='Mercaptopurine'))
    assert abs(drug_p-1.307299e-7)<1e-12
    mrds=[{'id':r['A'],'source_D19MRD':r.get('B'),'source_D46MRD':r.get('C'),'published_group':r['D']} for rn,r in sheets['Figure 3'] if rn>=3 and r.get('D') in ['C1','C2'] and r.get('A')]
    assert len(mrds)==len({r['id'] for r in mrds})==134
    assert sum(r['source_D19MRD'] is not None for r in mrds)==133
    assert sum(r['source_D46MRD'] is not None for r in mrds)==132
    # Preserve the workbook headers literally: these differ from manuscript day labels.
    for row in mrds:
        assert row['id'] in byid and byid[row['id']]['published_group']==row['published_group']
    counts=Counter(r['published_group'] for r in drug)
    medians={g:float(np.median([r['mercaptopurine_normalized_LC50'] for r in drug if r['published_group']==g])) for g in ['C1','C2']}
    assert medians['C1']>medians['C2']
    assert len(drug) == 172
    for name,records in [('published_UMAP_all194.csv',coords),('mercaptopurine_all_available.csv',drug),('MRD_source_headers_preserved.csv',mrds)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    verification={'source_url':'https://www.nature.com/articles/s41467-025-56229-7','workbook_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'discovery_total':len(coords),'discovery_group_counts':dict(Counter(r['published_group'] for r in coords)),'mercaptopurine_available_total':len(drug),'mercaptopurine_group_counts':dict(counts),'normalized_LC50_medians':medians,'reported_mercaptopurine_P':drug_p,'MRD_records':len(mrds),'MRD_header_caveat':'Workbook literally uses D19MRD/D46MRD; manuscript describes day15/day42. No silent relabelling or MRD plot made.','random_subsampling':False,'UMAP_recomputed':False,'Greenberg_model_run':False,'raw_expression_reconstructed_from_UMAP':False,'data_availability':'Raw patient sequencing data controlled via EGA/St Jude Cloud/dbGaP; these source workbooks are public.'}
    (OUT/'source_verification.json').write_text(json.dumps(verification,indent=2))
    rows=dict(sheets['Supp Figure 1'])
    assert rows[2]['A']=='id' and rows[3]['A']=='Subtype'
    assert [rows[i]['A'] for i in [4,5,6]]==['Age','Sex','WBC']
    columns=[c for c in rows[2] if c!='A']
    ids=np.array([rows[2][c] for c in columns],dtype=str)
    truth=np.array([rows[3][c] for c in columns],dtype=str)
    gene_rows=[rows[rn] for rn in sorted(rows) if rn>=7]
    genes=np.array([r['A'] for r in gene_rows],dtype=str)
    x=np.array([[float(r[c]) for r in gene_rows] for c in columns])
    assert x.shape==(194,252) and np.isfinite(x).all()
    assert len(set(ids))==194 and len(set(genes))==252
    assert Counter(truth)=={'C1':118,'C2':76}
    reference={r['A']:r['D'] for rn,r in sheets['Figure 1'] if rn>=3 and r.get('D') in ['C1','C2']}
    assert set(ids)==set(reference)
    assert all(reference[sid]==label for sid,label in zip(ids,truth))
    assert np.max(np.abs(x.mean(axis=0)))<1e-12
    assert np.max(np.abs(x.std(axis=0,ddof=1)-1))<1e-12
    np.savez_compressed(OUT/'prepared.npz',expression=x,sample_ids=ids,feature_ids=genes,labels=truth)
    meta=pd.DataFrame({'sample_id':ids,'published_subgroup':truth,'age':[rows[4].get(c) for c in columns], 'sex':[rows[5].get(c) for c in columns],'source_WBC':[rows[6].get(c) for c in columns]})
    meta.to_csv(OUT/'sample_metadata.csv',index=False)
    full_feasibility=feasibility(len(ids))
    assert not full_feasibility['feasible_under_safety_limit']
    plan={'cohort':'Li2025 ETV6::RUNX1 discovery cohort','n_samples':194,'n_genes':252,'source_sheet':'Supp Figure 1','source_workbook_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'source_url':'https://www.nature.com/articles/s41467-025-56229-7','matrix_scale':'provider per-gene standardized heatmap expression; numerically mean0 and sample SD1','source_feature_selection':'Supplementary Figure1 heatmap genes selected for C1/C2 differential expression, adjusted P<1e-15; identity with NMF252-gene set not established. Not independent de novo discovery','feature_selection_uses_source_C1_C2_labels':True,'local_feature_selection':'none; retain all252 supplied genes','sample_selection':'all194 source cases, no random subsampling or response-based filtering','demographics_and_subgroups_excluded_from_features':True,'log_transform':False,'additional_standardization':False,'scores':'W_ij = mean off-diagonal Euclidean distance - Euclidean distance_ij; W_ii=0','hierarchies':['average'],'temperature':1.0,'baseline_K_candidates':list(range(2,194)),'baseline_K_selection':'maximum Euclidean silhouette, smallerK breaks ties; no reference labels','feature_baseline_seed':3353,'seed_meaning':'algorithm initialization only, not sample selection','graph_neighbors':3,'model_scope':'exact within each declared binary hierarchy, NOT unrestricted exact','full_exact_feasibility':full_feasibility,'evaluation':'published C1/C2 agreement and post-fit exploratory drug sensitivity association; never used to choose parameters'}
    save_json(OUT/'cohort.json',plan)
    return json.loads((OUT / 'source_verification.json').read_text())

def prepare_inference(project_root):
    """Fit average-tree MAP and the original silhouette-selected baselines.

    Only expression enters fitting or K selection; labels/outcomes are joined
    afterwards. Exhaustive unrestricted inference is never allocated.
    """
    root = Path(project_root)
    DATA = root / 'results/selected/etv6/data'
    OUT = root / 'results/selected/etv6/inference'
    OUT.mkdir(parents=True, exist_ok=True)
    plan = json.loads((DATA / 'cohort.json').read_text())
    with np.load(DATA / 'prepared.npz', allow_pickle=False) as prepared:
        x = prepared['expression']; ids = prepared['sample_ids']
        genes = prepared['feature_ids']; truth = prepared['labels']
    assert x.shape == (194, 252) and len(set(ids)) == 194
    start=time.perf_counter()
    distances=squareform(pdist(x,metric='euclidean'))
    mean_distance=float(distances[np.triu_indices(len(x),1)].mean())
    scores=mean_distance-distances;np.fill_diagonal(scores,0)
    assert abs(scores[np.triu_indices(len(x),1)].mean())<1e-12
    assignments={};models={};pairs={};links={};method_records=[];hca_candidates={}
    with threadpool_limits(limits=1):
        for hierarchy in ['average']:
            st=time.perf_counter();model=fit_hierarchy(scores,temperature=1.,method=hierarchy)
            labels=partition_labels(model.map_clustering().masks,len(x))
            key=hierarchy+'_restricted_MAP';assignments[key]=labels;models[hierarchy]=model
            pair=model.pairwise_marginals()
            assert np.isfinite(pair).all() and pair.min()>=0 and pair.max()<=1
            np.testing.assert_allclose(pair,pair.T,atol=1e-12);np.testing.assert_allclose(np.diag(pair),1,atol=1e-12)
            pairs[key]=pair;links[hierarchy]=hierarchy_geometry(scores,hierarchy)
            method_records.append({'method':key,'scope':'exact within '+hierarchy+' hierarchy ONLY','K':len(np.unique(labels)),'seconds':time.perf_counter()-st,'silhouette':float(silhouette_score(distances,labels,metric='precomputed')) if 1<len(np.unique(labels))<len(x) else None})
            candidates=[];best=None
            for k in range(2,len(x)):
                hca=cut_tree(links[hierarchy],n_clusters=k).ravel()
                sil=float(silhouette_score(distances,hca,metric='precomputed'))
                candidates.append({'k':k,'silhouette':sil})
                if best is None or sil>best[0]:best=(sil,hca)
            hca_candidates[hierarchy]=candidates
            hkey=hierarchy+'_ordinary_HCA';assignments[hkey]=best[1]
            method_records.append({'method':hkey,'scope':'ordinary hierarchical clustering, silhouette-selected K','K':len(np.unique(best[1])),'seconds':None,'silhouette':best[0]})

        st=time.perf_counter();baselines=feature_baselines(x,graph_neighbors=3,seed=3353)
        baseline_seconds=time.perf_counter()-st
        for name,result in baselines['methods'].items():
            assignments[name]=result['labels']
            method_records.append({'method':name,'scope':'feature baseline, silhouette-selected K','K':result['k'],'seconds':None,'silhouette':result['silhouette']})

    # Only now compare assignments against published labels and responses.
    for record in method_records:
        labels=assignments[record['method']]
        record.update(ARI=float(adjusted_rand_score(truth,labels)),NMI=float(normalized_mutual_info_score(truth,labels)))
        record['cluster_sizes']={str(k):int(v) for k,v in zip(*np.unique(labels,return_counts=True))}
    frame=pd.DataFrame({'sample_id':ids,'published_subgroup':truth,**assignments})
    frame.to_csv(OUT/'assignments.csv',index=False)
    np.savez_compressed(OUT/'inference_arrays.npz',expression=x,sample_ids=ids,feature_ids=genes,scores=scores,distances=distances,average_linkage=links['average'],**pairs)
    save_json(OUT/'baseline_candidates.json',baselines)
    save_json(OUT/'HCA_candidates.json',hca_candidates)
    metrics=pd.DataFrame([{k:v for k,v in row.items() if k!='cluster_sizes'} for row in method_records]);metrics.to_csv(OUT/'methods.csv',index=False)
    clinical=pd.read_csv(DATA/'mercaptopurine_all_available.csv',dtype={'id':str})
    assert len(clinical)==172 and clinical.id.is_unique
    outcomes=frame.merge(clinical.rename(columns={'id':'sample_id','published_group':'clinical_published_subgroup'}),on='sample_id',how='left',validate='one_to_one')
    assert len(outcomes)==194 and outcomes.mercaptopurine_normalized_LC50.notna().sum()==172
    observed=outcomes.clinical_published_subgroup.notna()
    assert (outcomes.loc[observed,'published_subgroup']==outcomes.loc[observed,'clinical_published_subgroup']).all()
    outcomes.to_csv(OUT/'assignments_with_mercaptopurine.csv',index=False)
    leaves = leaves_list(links['average'])
    assert sorted(leaves.tolist()) == list(range(194))
    leaf_frame = outcomes.iloc[leaves].copy()
    leaf_frame.insert(0, 'leaf_position', np.arange(194))
    leaf_frame.to_csv(OUT / 'average_leaf_annotations.csv', index=False)
    masks = [1 << i for i in range(194)]
    model = models['average']
    for row in links['average']:
        a, b = int(row[0]), int(row[1])
        mask = masks[a] | masks[b]
        assert model.children[mask] == (masks[a], masks[b])
        masks.append(mask)
    assert set(masks) == set(model.energies)
    verification = {
        'plan': plan, 'n_samples': 194, 'n_genes': 252,
        'gene_mean_max_abs': float(np.abs(x.mean(axis=0)).max()),
        'gene_sample_SD_max_abs_error': float(np.abs(x.std(axis=0, ddof=1)-1).max()),
        'full_exact_executed': False, 'random_sample_selection': False,
        'UMAP_used_as_features': False, 'clinical_outcomes_used_for_clustering': False,
        'clinical_measurements_joined': 172, 'methods': method_records,
        'feature_baseline_seconds': baseline_seconds,
        'feature_baseline_graph_components': baselines['metadata']['graph_components'],
        'plot_verification': {'average': {
            'n_leaves': 194, 'n_nodes': len(masks),
            'all_exact_source_IDs_once': True, 'topology_matches_inference': True,
            'source_order_indices': leaves.tolist()}},
        'total_seconds': time.perf_counter()-start,
        'versions': {'python': platform.python_version(), 'numpy': np.__version__,
                     'scipy': scipy.__version__, 'sklearn': sklearn.__version__}}
    save_json(OUT / 'verification.json', verification)
    return verification
