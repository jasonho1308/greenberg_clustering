"""Audit GSE33315 primary files and prepare a sample-level B-ALL benchmark.
Run using project Pixi. No patient identifiers are inferred from sample names.
"""
from pathlib import Path
import csv, gzip, hashlib, json, collections, sys
import numpy as np

D = Path(__file__).resolve().parent
R = D / 'raw'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save_json(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False) + '\n')

receipts = json.loads((D/'source_receipts.json').read_text())
for receipt in receipts:
    p = Path(receipt['path'])
    assert p.stat().st_size == receipt['bytes'] and sha(p) == receipt['sha256']
    if p.name.endswith('.gz'):
        with gzip.open(p, 'rt') as f:
            first = next(f)
        valid = first.startswith('!Series_title')
    else:
        valid = p.read_text().startswith(('^SERIES = ', '^SAMPLE = '))
    receipt['content_validated_as_geo_record'] = valid
    receipt['used_for_preparation'] = valid and p.name.startswith(('GSE33315', 'GSM'))
    if not valid:
        receipt['limitation'] = 'HTTP 200 HTML is not a GEO SOFT record; not used.'
save_json(D/'source_receipts.json', receipts)

raw = R/'GSE33315_series_matrix.txt.gz'
meta = collections.defaultdict(list)
features, values, begin, end = [], [], None, None
with gzip.open(raw, 'rt') as f:
    for line_no, line in enumerate(f, 1):
        if not line.strip():
            continue
        if line.strip() == '!series_matrix_table_begin':
            begin = line_no
            header = next(csv.reader([next(f)], delimiter='\t'))
            break
        row = next(csv.reader([line], delimiter='\t'))
        meta[row[0]].append(row[1:])
    for line_no, line in enumerate(f, begin + 2):
        if line.strip() == '!series_matrix_table_end':
            end = line_no
            break
        row = next(csv.reader([line], delimiter='\t'))
        assert len(row) == len(header), (line_no, len(row), len(header))
        features.append(row[0])
        values.append([float(v) for v in row[1:]])
    assert end is not None and not f.read().strip()
all_expression = np.asarray(values, dtype=np.float64).T
ids = meta['!Sample_geo_accession'][0]
assert header == ['ID_REF'] + ids
assert len(ids) == len(set(ids)) == all_expression.shape[0]
assert len(features) == len(set(features)) == all_expression.shape[1]
assert np.isfinite(all_expression).all()
assert all(len(v) == len(ids) for k, rows in meta.items() if k.startswith('!Sample_') for v in rows)
assert set(meta['!Sample_data_row_count'][0]) == {str(len(features))}
series = (R/'GSE33315_series.soft.txt').read_text()
series_ids = [l.partition(' = ')[2] for l in series.splitlines() if l.startswith('!Series_sample_id = ')]
assert series_ids == ids

# Exact, mutually exclusive metadata pairs; no gene selection or prefix guessing.
label_map = {
    ('1_Hyperdiploid', 'High hyperdiploid B-precursor ALL'): 'High-hyperdiploid',
    ('2_TCF3-PBX1', 'TCF3-PBX1 B-precursor ALL'): 'TCF3-PBX1',
    ('3_ETV6_RUNX1', 'ETV6-RUNX1 B-precursor ALL'): 'ETV6-RUNX1',
    ('4_MLL', 'MLL-rearranged B-precursor ALL'): 'MLL-rearranged',
    ('5_Ph', 'BCR-ABL1 B-precursor ALL'): 'BCR-ABL1',
    ('6_Hypo', 'B-precursor ALL with hypodiploid karyotype'): 'Hypodiploid',
}
char_rows = meta['!Sample_characteristics_ch1']
subtype_rows = [v for v in char_rows if any(s.startswith('subtype: ') for s in v)]
assert len(subtype_rows) == 1
subtypes = [s.removeprefix('subtype: ') for s in subtype_rows[0]]
descriptions = meta['!Sample_description'][0]
rows = []
metadata_keys = []
for key, vs in meta.items():
    if key.startswith('!Sample_'):
        for j, v in enumerate(vs):
            metadata_keys.append((key.removeprefix('!Sample_') + (f'__{j+1}' if len(vs)>1 else ''), v))
for i, sid in enumerate(ids):
    label = label_map.get((subtypes[i], descriptions[i]), '')
    reason = '' if label else ('not_B_precursor_ALL' if 'B-precursor ALL' not in descriptions[i] else 'miscellaneous_karyotype_not_a_defined_molecular_class')
    row = {'source_index': i, 'sample_id': sid, 'label': label, 'raw_subtype': subtypes[i], 'included': bool(label), 'exclusion_reason': reason}
    row.update({key: v[i] for key,v in metadata_keys})
    rows.append(row)
selected = [r for r in rows if r['included']]
idx = [r['source_index'] for r in selected]
assert all(meta['!Sample_platform_id'][0][i] == 'GPL96' for i in idx)
assert all(meta['!Sample_source_name_ch1'][0][i] == 'Leukemic cells obtained from bone marrow or blood at diagnosis' for i in idx)
# Explicit patient/donor identity is absent. Unique sample titles are NOT patient IDs.
identity_fields = [k for k in meta if any(t in k.lower() for t in ['patient', 'donor', 'subject'])]
identity_characteristics = [s for v in char_rows for s in v if s.lower().startswith(('patient:', 'patient id:', 'patient_id:', 'donor:', 'subject:'))]
assert not identity_fields and not identity_characteristics

fields = list(rows[0])
def tsv(path, entries):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f, delimiter='\t', fieldnames=fields);w.writeheader();w.writerows(entries)
tsv(D/'source_samples.tsv', rows)
tsv(D/'samples.tsv', selected)
tsv(D/'excluded_samples.tsv', [r for r in rows if not r['included']])
X = np.ascontiguousarray(all_expression[idx, :])
np.savez_compressed(D/'prepared.npz', expression=X,
    sample_ids=np.asarray([r['sample_id'] for r in selected], dtype=str),
    labels=np.asarray([r['label'] for r in selected], dtype=str),
    feature_ids=np.asarray(features, dtype=str))

# Compare complete sample tables against the series matrix, not previews.
checked = []
for p in sorted(R.glob('GSM*.soft.txt')):
    text = p.read_text()
    if not text.startswith('^SAMPLE = '): continue
    ls = text.splitlines(); sample_id=ls[0].partition(' = ')[2]
    i=ids.index(sample_id)
    sm=collections.defaultdict(list)
    for l in ls[1:]:
        if l.startswith('!sample_table_begin'): break
        if ' = ' in l:
            k, v=l.split(' = ',1); sm[k].append(v)
    assert sm['!Sample_title'][0] == meta['!Sample_title'][0][i]
    assert sm['!Sample_description'][0] == descriptions[i]
    assert sm['!Sample_characteristics_ch1'] == [v[i] for v in char_rows if v[i]]
    b=ls.index('!sample_table_begin');e=ls.index('!sample_table_end')
    table=list(csv.reader(ls[b+1:e], delimiter='\t'))
    assert table[0][0:2] == ['ID_REF','VALUE']
    # Individual SOFT tables reorder some AFFX control IDs relative to matrix.
    # Join by the exact feature identifier, retaining matrix order in the NPZ.
    sample_values = {r[0]: float(r[1]) for r in table[1:]}
    assert len(sample_values) == len(table)-1 == len(features)
    assert set(sample_values) == set(features)
    np.testing.assert_array_equal(np.asarray([sample_values[k] for k in features]), all_expression[i])
    checked.append(sample_id)

# Mandatory artifact reread with no pickle and exact metadata/value/feature joins.
with np.load(D/'prepared.npz', allow_pickle=False) as z:
    assert set(z.files) == {'expression','sample_ids','labels','feature_ids'}
    assert z['expression'].dtype == np.float64 and z['expression'].shape == X.shape
    for k in ['sample_ids','labels','feature_ids']: assert z[k].dtype.kind == 'U'
    with (D/'samples.tsv').open() as f: reread=list(csv.DictReader(f, delimiter='\t'))
    assert list(z['sample_ids']) == [r['sample_id'] for r in reread]
    assert list(z['labels']) == [r['label'] for r in reread]
    assert [int(r['source_index']) for r in reread] == idx == sorted(idx)
    np.testing.assert_array_equal(z['feature_ids'], features)
    np.testing.assert_array_equal(z['expression'], all_expression[idx,:])

counts=dict(sorted(collections.Counter(r['label'] for r in selected).items()))
report={
 'accession':'GSE33315','benchmark_unit':'GEO sample, not verified independent patient',
 'n_samples':len(selected),'n_features':len(features),'n_classes':len(counts),'class_counts':counts,
 'source_n_samples':len(ids),'source_n_features':len(features),'n_excluded':len(rows)-len(selected),
 'label_field':'!Sample_characteristics_ch1 subtype, gated by exact !Sample_description B-precursor ALL annotation',
 'label_mapping':[{'raw_subtype':k[0],'description':k[1],'label':v} for k,v in label_map.items()],
 'platform':'GPL96 / Affymetrix Human Genome U133A',
 'expression':{'dtype':'float64','orientation':'samples_by_features','provider_processing':list(set(meta['!Sample_data_processing'][0])),
  'log_status':'NOT log transformed: provider MAS5.0 signal intensity; preserved unchanged',
  'transformation':'Column subset and transpose only. No log, standardization, imputation, gene collapse, feature selection, or batch correction.',
  'feature_selection':'All original 22283 probe-set rows preserved in original order, including controls; none dropped.',
  'min':float(X.min()),'max':float(X.max()),'quantiles':np.quantile(X,[0,.01,.5,.99,1]).tolist()},
 'patient_mapping':{'available':False,'n_independent_patients':None,'patient_ids_npz':'omitted',
  'explicit_identity_fields':identity_fields,'explicit_identity_characteristics':identity_characteristics,
  'sample_title_unique_count':len(set(r['title'] for r in selected)),
  'verified_repeat_patient_ids':[],'n_removed_verified_repeat_patients':0,
  'deduplication':'No verified patient identifiers available; no patient deduplication claimed. Unique GSMs and titles do not establish independent patients.'},
 'exclusions_by_description':dict(collections.Counter(r['description'] for r in rows if not r['included'])),
 'critical_exclusion':{'sample_id':'GSM705866','raw_subtype':'4_MLL','description':'MLL-rearranged T-lineage ALL','included':False},
 'limitations':[
  'The requested preference for >=100 independently verified patients could not be established. This is a 330-sample benchmark, not a 330-patient claim.',
  'One accession can contain overlapping historical cohorts and technical/batch structure; patient mapping and batch covariates are unavailable.',
  'GSE28497 overlaps GSE33315 and sample relations mention GSE122505; do not treat these accessions as independent validation cohorts.',
  'Provider class labels are molecular/cytogenetic categories, not modern exhaustive molecular taxonomy. MLL-rearranged and hypodiploid are broad classes; no additional subclass inferred.',
  'Labels are provider annotations, not independently reassayed truth; no label-driven expression feature selection was performed.',
  'Provider normalized intensity is not log expression. Downstream analysis must make any log2 transform explicit and label-blind.',
  'GSE270185 was not used: heterogeneous AML/BCP-ALL design, raw counts, and potentially overlapping cytogenetic fusion annotations; no subtype truth inferred from lineage/project labels.',
  'An exploratory request for GSM705535 returned HTTP 200 HTML, not SOFT, and was not used.'
 ],
 'evidence':{'series_description':meta['!Series_overall_design'][0],
  'series_source':str(R/'GSE33315_series.soft.txt'),'sample_primary_records_checked_full_tables':checked,
  'source_metadata_fields':list(meta),'series_matrix_table_begin_line':begin,'series_matrix_table_end_line':end,
  'same_bytes_as_discovery_cache':sha(raw)==sha(Path('/Users/jason/.hermes/profiles/study/cache/scratch/large-ball-discovery/GSE33315_series_matrix.txt.gz'))},
 'raw_files':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(R.iterdir()) if p.is_file()],
 'artifact_files':{p.name:{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in [D/'prepared.npz',D/'samples.tsv',D/'source_samples.tsv',D/'excluded_samples.tsv',D/'source_receipts.json']},
 'verification':{'allow_pickle':False,'exact_sample_metadata_joins':True,'all_values_equal_source_subset':True,'all_original_features_in_order':True,'full_primary_sample_tables_checked':len(checked),'finite_expression':True},
 'python_executable':sys.executable,
}
save_json(D/'cohort.json',report)
save_json(D/'verification.json',{'shape':list(X.shape),'class_counts':counts,'sha256':sha(D/'prepared.npz'),'checks':report['verification'],'npz_keys':['expression','sample_ids','labels','feature_ids']})
print(json.dumps({'shape':list(X.shape),'class_counts':counts,'patient_mapping_available':False,'primary_sample_tables_checked':checked,'npz_sha256':sha(D/'prepared.npz'),'matrix_sha256':sha(raw),'boundaries':[begin,end]},indent=2))
