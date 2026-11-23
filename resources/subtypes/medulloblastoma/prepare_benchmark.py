"""Prepare/audit GSE37418 without changing provider values or inferring labels."""
from pathlib import Path
import csv, gzip, io, json, hashlib, datetime, collections, sys
import numpy as np
import pandas as pd
OUT=Path('/Users/jason/Documents/Code/HKU/COMP3353/resources/subtypes/medulloblastoma')
MATRIX=OUT/'GSE37418_series_matrix.txt.gz'
SOFT=OUT/'GSE37418_family.soft.gz'
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def dump(name,data): (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
# Parse complete primary matrix header and data without name or column repair.
meta=collections.defaultdict(list); body=[]; inside=False
with gzip.open(MATRIX,'rt') as f:
 for line in f:
  if line.startswith('!series_matrix_table_begin'): inside=True; continue
  if line.startswith('!series_matrix_table_end'): inside=False; break
  if inside: body.append(line)
  elif line.startswith('!'):
   row=next(csv.reader([line],delimiter='\t')); meta[row[0]].append(row[1:])
frame=pd.read_csv(io.StringIO(''.join(body)),sep='\t',index_col=0)
frame.index=frame.index.astype(str)
assert frame.index.is_unique and frame.columns.is_unique
ids=meta['!Sample_geo_accession'][0]
assert list(frame.columns)==ids and len(set(ids))==len(ids)
assert frame.shape==(54675,76)
full=frame.to_numpy(dtype=np.float64).T
assert np.isfinite(full).all()
# Independently parse every family SOFT sample metadata and expression table.
soft_meta={}; soft_value_descriptions={}; platform_meta=collections.defaultdict(list)
current=None; mode=None; table=False; table_columns=None; values=[]; features=[]; checked=[]
with gzip.open(SOFT,'rt') as f:
 for line in f:
  line=line.rstrip('\r\n')
  if line.startswith('^'):
   kind,value=line.split(' = ',1); mode=kind; current=value
   if kind=='^SAMPLE': soft_meta[current]=collections.defaultdict(list)
   continue
  if mode=='^PLATFORM' and line.startswith('!Platform_'):
   key,value=line.split(' = ',1); platform_meta[key].append(value)
  if mode!='^SAMPLE': continue
  if line.startswith('!Sample_'):
   key,value=line.split(' = ',1); soft_meta[current][key].append(value)
  elif line.startswith('#VALUE = '): soft_value_descriptions[current]=line.split(' = ',1)[1]
  elif line=='!sample_table_begin': table=True; table_columns=None; features=[]; values=[]
  elif line=='!sample_table_end':
   assert table and current in frame.columns
   assert len(features)==len(set(features))==len(frame.index),current
   assert set(features)==set(frame.index),current
   np.testing.assert_array_equal(np.asarray(values,dtype=np.float64),frame.loc[features,current].to_numpy(dtype=np.float64),err_msg=current)
   checked.append(current); table=False
  elif table:
   row=line.split('\t')
   if table_columns is None:
    table_columns=row; fi=row.index('ID_REF'); vi=row.index('VALUE')
   else: features.append(row[fi]); values.append(float(row[vi]))
assert set(soft_meta)==set(ids)==set(checked) and len(checked)==len(ids)
# Require exact correspondence for every sample-level metadata field, including labels.
for key,rows in meta.items():
 if not key.startswith('!Sample_'):continue
 for i,sid in enumerate(ids):
  assert [row[i] for row in rows]==soft_meta[sid][key],(sid,key)
series_samples=[line.strip().split(' = ',1)[1] for line in (OUT/'GSE37418_series_metadata.txt').read_text().splitlines() if line.startswith('!Series_sample_id = ')]
assert series_samples==ids
label_map={'WNT':'WNT','SHH':'SHH','G3':'Group3','G4':'Group4'}
records=[]
for i,sid in enumerate(ids):
 sm=soft_meta[sid]; chars={}
 for value in sm['!Sample_characteristics_ch1']:
  key,val=value.split(': ',1); assert key not in chars; chars[key]=val
 assert sm['!Sample_description']==['primary tumor'] and sm['!Sample_source_name_ch1']==['Medulloblastoma']
 raw=chars['subgroup']; included=raw in label_map
 reason='' if included else ('unknown subgroup U' if raw=='U' else 'noncanonical/ambiguous provider subgroup: '+raw)
 records.append({'sample_id':sid,'source_title':sm['!Sample_title'][0],'source_column_index':i,'source_name':sm['!Sample_source_name_ch1'][0],'description':sm['!Sample_description'][0],'platform':sm['!Sample_platform_id'][0],'raw_subgroup':raw,'label':label_map.get(raw,''),'included':included,'exclusion_reason':reason,'age':chars['age'],'sex':chars['Sex'],'ethnic':chars['ethnic'],'m_stage_as_provided':chars['m stage']})
source=pd.DataFrame(records); samples=source[source.included].reset_index(drop=True)
keep=source.included.to_numpy(); expression=full[keep].copy()
assert expression.shape==(73,54675)
# Patient identifiers are not supplied: do not relabel sample titles as patients.
patient_keys=[key for sm in soft_meta.values() for key in sm if any(x in key.lower() for x in ['patient','subject','donor','individual','replicate'])]
patient_characteristic_keys=sorted({value.split(':',1)[0] for sm in soft_meta.values() for value in sm['!Sample_characteristics_ch1'] if any(x in value.split(':',1)[0].lower() for x in ['patient','subject','donor','individual','replicate'])})
assert not patient_keys and not patient_characteristic_keys
source.to_csv(OUT/'source_samples.tsv',sep='\t',index=False)
samples.to_csv(OUT/'samples.tsv',sep='\t',index=False)
np.savez_compressed(OUT/'prepared.npz',expression=expression,sample_ids=samples.sample_id.to_numpy(dtype=str),labels=samples.label.to_numpy(dtype=str),feature_ids=frame.index.to_numpy(dtype=str))
dump('sample_metadata.json',soft_meta)
processing=sorted({p for sm in soft_meta.values() for p in sm['!Sample_data_processing']})
value_desc=sorted(set(soft_value_descriptions.values()))
assert len(processing)==len(value_desc)==1
assert value_desc==['natural log start transformed MAS5.0 signal intensity = ln(signal +20)']
counts={str(k):int(v) for k,v in samples.label.value_counts().sort_index().items()}
source_counts={str(k):int(v) for k,v in source.raw_subgroup.value_counts().sort_index().items()}
duplicate_titles=source[source.source_title.duplicated(keep=False)].sample_id.tolist()
row_hashes=[hashlib.sha256(row.tobytes()).hexdigest() for row in full]
duplicate_expression=[ids[i] for i,h in enumerate(row_hashes) if row_hashes.count(h)>1]
receipts=[json.loads(p.read_text()) for p in sorted(OUT.glob('*.http.json'))]
for receipt in receipts:
 assert sha(OUT/receipt['filename'])==receipt['sha256']
cohort={
 'dataset':'GSE37418','title':meta['!Series_title'][0][0],
 'source_url':'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE37418',
 'source_files':receipts,'platform':{'accession':'GPL570','title':platform_meta['!Platform_title'][0],'technology':platform_meta['!Platform_technology'][0]},
 'source_sample_count':len(ids),'eligible_sample_count':len(samples),'n':len(samples),'p':frame.shape[0],
 'observation_unit':'GEO expression sample; independent patients not verified',
 'classes':counts,'source_raw_subgroups':source_counts,
 'label_source':'Provider !Sample_characteristics_ch1 subgroup field; exact matrix-to-family-SOFT cross-check. No labels inferred from expression or clustering.',
 'label_map':label_map,'eligibility_rule':'Include every primary medulloblastoma tumor with exact provider subgroup WNT, SHH, G3 or G4; exclude U and SHH OUTLIER; no expression-based sample exclusion.',
 'excluded_count':int((~source.included).sum()),'normal_count':0,
 'exclusions':source[~source.included].to_dict(orient='records'),
 'preprocessing':{'provider_processing_verbatim':processing[0],'provider_value_description_verbatim':value_desc[0],'already_normalized':True,'already_log_transformed':True,'log_base':'e','provider_transform':'ln(MAS5 signal + 20)','normalization':'MAS 5.0 Affymetrix defaults; global scaling; trimmed mean target intensity 100','local_transformation':'None. Parse decimal provider values to float64 and transpose features x samples to samples x features. No second log, centering, scaling, feature selection, imputation, gene mapping, or label-based preprocessing.','feature_unit':'GPL570 probe set ID; all 54,675 provider rows retained, including any control probes; not 54,675 distinct genes.'},
 'independence':{'patient_ids_available':False,'patient_ids_saved':False,'patient_uniqueness_verified':False,'source_gsm_unique':len(set(ids))==len(ids),'source_title_unique':len(set(source.source_title))==len(ids),'duplicate_sample_titles':duplicate_titles,'exact_duplicate_expression_samples':duplicate_expression,'patient_identity_keys_found':patient_keys,'patient_characteristic_keys_found':patient_characteristic_keys,'limitation':'No explicit patient/subject/donor identifier or patient-to-sample map in primary matrix or family SOFT. Unique SJMB titles are retained as source_title, not asserted to be patient IDs. Repeated patient identity cannot be ruled out. No patient_ids array emitted; report sample-level clustering only.'},
 'expression_stats':{'shape':list(expression.shape),'dtype':str(expression.dtype),'min':float(expression.min()),'max':float(expression.max()),'quantiles':np.quantile(expression,[0,.01,.25,.5,.75,.99,1]).tolist(),'missing_or_nonfinite_count':int((~np.isfinite(expression)).sum()),'constant_feature_count':int((np.ptp(expression,axis=0)==0).sum())},
 'npz_schema':{'expression':'float64 [n,p]','sample_ids':'Unicode [n] GEO GSM IDs','labels':'Unicode [n] canonical molecular subgroup','feature_ids':'Unicode [p] original provider probe set IDs','patient_ids':'intentionally absent: not provided'},
 'verification':{'primary_series_sample_order_matches_matrix':True,'matrix_metadata_matches_soft_all_sample_fields':True,'soft_expression_matches_matrix_all_source_samples_exactly':True,'all_source_sample_count':len(checked),'all_source_expression_values_checked':int(full.size),'feature_ids_unique':True,'sample_ids_unique':True,'outputs_reread_allow_pickle_false':True},
 'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'software':{'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__},
 'scope':'Unsupervised clustering benchmark labels for external evaluation; not evidence of supervised classification or independent clinical validation.'}
dump('cohort.json',cohort)
# Reopen final files and join using actual source identifiers, not row assumptions.
with np.load(OUT/'prepared.npz',allow_pickle=False) as z:
 assert set(z.files)=={'expression','sample_ids','labels','feature_ids'}
 assert all(z[k].dtype.kind=='U' for k in ('sample_ids','labels','feature_ids'))
 reread=pd.read_csv(OUT/'samples.tsv',sep='\t',keep_default_na=False)
 np.testing.assert_array_equal(z['sample_ids'],reread.sample_id.to_numpy(dtype=str))
 joined=source.set_index('sample_id').loc[z['sample_ids']]
 assert joined.included.all()
 np.testing.assert_array_equal(z['labels'],joined.label.to_numpy(dtype=str))
 np.testing.assert_array_equal(z['feature_ids'],frame.index.to_numpy(dtype=str))
 np.testing.assert_array_equal(z['expression'],frame.loc[z['feature_ids'],z['sample_ids']].to_numpy().T)
 assert len(z['sample_ids'])+len(source[~source.included])==len(ids)
manifest={p.name:{'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in {'artifacts.sha256.json','verification.json'}}
dump('artifacts.sha256.json',manifest)
report={'status':'PASS','artifact':str(OUT/'prepared.npz'),'shape':list(expression.shape),'classes':counts,'source_raw_subgroups':source_counts,'exclusions':cohort['exclusions'],'all_source_values_checked':int(full.size),'expression_stats':cohort['expression_stats'],'patient_uniqueness_verified':False,'files':manifest}
dump('verification.json',report)
print(json.dumps(report,indent=2))
