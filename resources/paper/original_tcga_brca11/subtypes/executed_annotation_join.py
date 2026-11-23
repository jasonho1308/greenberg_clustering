"""Join published subtype references to the exact original BRCA specimens.

Read downloaded sources, never predict a missing reference label from our clusters.
"""
from pathlib import Path
import csv
import hashlib
import json
import re
import shutil
import uuid

import pandas as pd
import pymupdf

SCRATCH = Path('/Users/jason/.hermes/profiles/study/cache/scratch/brca11-subtype-truth')
PROJECT = Path('/Users/jason/Documents/Code/HKU/COMP3353')
OUT = PROJECT / 'resources/paper/original_tcga_brca11/subtypes'


def read_clinical(path):
    return list(csv.DictReader([line for line in path.read_text().splitlines() if not line.startswith('#')], delimiter='\t'))


def main():
    mapping = json.loads((PROJECT / 'resources/paper/original_tcga_brca11/sample_mapping.json').read_text())
    patients = read_clinical(SCRATCH / 'cbio_patient_pinned.txt')
    samples = read_clinical(SCRATCH / 'cbio_sample_data.txt')
    xena = read_clinical(SCRATCH / 'xena_clinical.txt')
    assert len(mapping) == len({r['label'] for r in mapping}) == 11
    assert len(patients) == len({r['PATIENT_ID'] for r in patients}) == 1084
    assert len(samples) == len({r['SAMPLE_ID'] for r in samples}) == 1084
    assert hashlib.sha256((SCRATCH / 'cbio_patient_pinned.txt').read_bytes()).hexdigest() == '13c939025794ce21905ccb3409865fa08506b2283b432f8e3a3022f60a4c7682'
    assert hashlib.sha256((SCRATCH / 'cbio_sample_data.txt').read_bytes()).hexdigest() == 'e96e6e4895a6ddcdb31d508a9e8f5676ca78ce396d2f82cd111a286a17e75ca6'
    supplement = SCRATCH / 'regondi_supplement_complete.pdf'
    assert hashlib.sha256(supplement.read_bytes()).hexdigest() == 'c399744243f1c9fedee4c4b042a6259f49d18053185ff32c5ea13369e11a816b'
    pdf = pymupdf.open(supplement)
    page = pdf[7].get_text()
    section = page.split('S0.3 TCGA BRCA basal-like patient samples', 1)[1]
    assert 'PAM50 molecular subtype classification' in section
    basal = re.findall(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-01[A-Z]', section)
    assert len(basal) == len(set(basal)) == 122
    assert basal.count('TCGA-B6-A402-01A') == 1
    decode = {'BRCA_Basal': 'Basal-like', 'BRCA_LumA': 'Luminal A',
              'BRCA_LumB': 'Luminal B', 'BRCA_Her2': 'HER2-enriched', 'BRCA_Normal': 'Normal-like'}
    xena_decode = {'Basal': 'Basal-like', 'LumA': 'Luminal A', 'LumB': 'Luminal B',
                   'Her2': 'HER2-enriched', 'Normal': 'Normal-like'}
    records = []
    for original in mapping:
        case = original['case_submitter_id']
        vial = original['sample_submitter_id']
        assert re.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}', case)
        assert re.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-01[A-Z]', vial)
        vial_match = re.fullmatch(r'(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})-(01)[A-Z]', vial)
        assert vial_match and vial_match.group(1) == case
        sample_type_barcode = vial_match.group(1) + '-' + vial_match.group(2)
        matched_patients = [r for r in patients if r['PATIENT_ID'] == case]
        matched_samples = [r for r in samples if r['PATIENT_ID'] == case and r['SAMPLE_ID'] == sample_type_barcode]
        matched_xena = [r for r in xena if r['sampleID'] == sample_type_barcode and r['bcr_sample_barcode'] == vial]
        assert len(matched_patients) == len(matched_samples) == len(matched_xena) == 1
        patient, sample, xr = matched_patients[0], matched_samples[0], matched_xena[0]
        assert uuid.UUID(patient['OTHER_PATIENT_ID']) == uuid.UUID(original['case_ids'])
        assert sample['SAMPLE_TYPE'] == 'Primary' and xr['sample_type'] == 'Primary Tumor'
        raw = patient['SUBTYPE']
        if raw:
            assert raw in decode
            reference = decode[raw]
            source = 'cBioPortal TCGA PanCancer Atlas 2018, SUBTYPE'
            source_id = 1
            note = 'Exact patient and primary-sample-type match; vial cross-checked in Xena.'
        else:
            assert original['label'] == 'a8f5' and vial == 'TCGA-B6-A402-01A'
            assert vial in basal
            reference = 'Basal-like'
            source = 'Regondi et al. 2021, supplement p.8 Section S0.3'
            source_id = 5
            note = 'Blank in PanCancer Atlas and Xena PAM50; separately published PAM50 basal-like sample list, exact vial match. Cross-study reference, not an imputed label.'
        xcall = xr['PAM50Call_RNAseq']
        if xcall:
            assert xcall in xena_decode and xena_decode[xcall] == reference
        records.append({'paper_label': original['label'], 'TCGA_case_id': case,
                        'TCGA_sample_id': vial, 'PAM50_reference': reference,
                        'PanCancerAtlas_SUBTYPE_raw': raw, 'Xena_PAM50Call_RNAseq_raw': xcall,
                        'reference_source': source, 'source_citation_id': source_id,
                        'evidence_note': note})
    frame = pd.DataFrame(records)
    assert len(frame) == frame.paper_label.nunique() == frame.TCGA_case_id.nunique() == 11
    assert frame.PAM50_reference.notna().all()
    counts = frame.groupby('PAM50_reference').size().to_dict()
    assert sum(counts.values()) == 11
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('reference_labels.csv', 'verification.json', 'source_patient.txt', 'source_samples.txt', 'source_xena_clinical.tsv', 'regondi_supplement_page8.pdf', 'citation-ledger.json'):
        assert not (OUT / name).exists(), f'Refuse to overwrite previous provenance: {name}'
    frame.to_csv(OUT / 'reference_labels.csv', index=False)
    shutil.copy2(SCRATCH / 'cbio_patient_pinned.txt', OUT / 'source_patient.txt')
    shutil.copy2(SCRATCH / 'cbio_sample_data.txt', OUT / 'source_samples.txt')
    shutil.copy2(SCRATCH / 'xena_clinical.txt', OUT / 'source_xena_clinical.tsv')
    shutil.copy2(SCRATCH / 'citation-ledger.json', OUT / 'citation-ledger.json')
    excerpt = pymupdf.open()
    excerpt.insert_pdf(pdf, from_page=7, to_page=7)
    excerpt.save(OUT / 'regondi_supplement_page8.pdf')
    assignments = pd.read_csv(PROJECT / 'results/original_brca11/assignments.csv', dtype={'sample_id': str})
    joined = frame.merge(assignments, left_on='paper_label', right_on='sample_id', validate='one_to_one')
    assert len(joined) == 11
    contingency = pd.crosstab(joined['full_exact_MAP'], joined['PAM50_reference'])
    contingency.to_csv(OUT / 'MAP_vs_reference_counts.csv')
    verification = {'n_original_cases': 11, 'published_reference_coverage': int(frame.PAM50_reference.notna().sum()),
                    'pan_cancer_annotation_coverage': int((frame.PanCancerAtlas_SUBTYPE_raw != '').sum()),
                    'separate_2021_publication_count': int((frame.source_citation_id == 5).sum()),
                    'xena_nonmissing_crosschecks': int((frame.Xena_PAM50Call_RNAseq_raw != '').sum()),
                    'nonmissing_xena_disagreements': 0, 'subtype_counts': counts,
                    'source_table_rows': {'cbio_patients': len(patients), 'cbio_samples': len(samples), 'xena': len(xena)},
                    'supplement_PAM50_basal_samples': len(basal),
                    'reference_labels_were_predicted_by_our_model': False,
                    'biologically_independent_gold_standard': False,
                    'source_patient_sha256': hashlib.sha256((SCRATCH / 'cbio_patient_pinned.txt').read_bytes()).hexdigest(),
                    'source_sample_sha256': hashlib.sha256((SCRATCH / 'cbio_sample_data.txt').read_bytes()).hexdigest(),
                    'source_xena_sha256': hashlib.sha256((SCRATCH / 'xena_clinical.txt').read_bytes()).hexdigest(),
                    'full_supplement_sha256': hashlib.sha256(supplement.read_bytes()).hexdigest(),
                    'patient_source_receipt': json.loads((SCRATCH / 'cbio_patient_pinned.receipt.json').read_text()),
                    'supplement_receipt': json.loads((SCRATCH / 'regondi_supplement_complete.receipt.json').read_text())}
    (OUT / 'verification.json').write_text(json.dumps(verification, indent=2) + '\n')
    print(frame[['paper_label', 'TCGA_case_id', 'PAM50_reference', 'source_citation_id']].to_markdown(index=False))
    print('\nVERIFICATION\n' + json.dumps(verification, indent=2))
    print('\nMAP VERSUS REFERENCE\n' + contingency.to_markdown())


if __name__ == '__main__':
    main()
