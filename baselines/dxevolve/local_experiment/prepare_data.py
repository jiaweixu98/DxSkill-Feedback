"""Reconstruct upstream DxEvolve record schema from the fixed authorized CDM ZIP."""
import ast, csv, hashlib, io, json, os, pickle, zipfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ["DXSKILL_PROJECT"]).resolve()
ARCHIVE = Path(os.environ["DXEVOLVE_ARCHIVE"]).resolve()
PARENT = PROJECT/'splits/train1000-holdout400-seed42.json'
SPLIT = PROJECT/'splits/confirmation400-matchedmix-seed20260924.json'

def prepare():
    out = ROOT/'local_data'
    out.mkdir(exist_ok=True)
    split = json.loads(SPLIT.read_text())
    parent = json.loads(PARENT.read_text())
    assert split['confirmation']['parent_split_sha256'] == hashlib.sha256(PARENT.read_bytes()).hexdigest()
    assert split['archive_sha256'] == parent['archive_sha256']
    assert not ({x['patient_id'] for x in split['holdout']} & {x['patient_id'] for x in parent['train'] + parent['holdout']})
    split['train'] = parent['train']
    digest = hashlib.file_digest(ARCHIVE.open('rb'), 'sha256').hexdigest()
    assert digest == split['archive_sha256']
    selected = split['train'][:250] + split['holdout']
    assert len(selected) == 650
    assert len({x['patient_id'] for x in selected}) == 650
    cases = {str(x['admission_id']): {'Patient History':'', 'Physical Examination':'',
        'Laboratory Tests':{},'Microbiology':{},'Reference Range Lower':{},'Reference Range Upper':{},
        'Radiology':[], 'Discharge Diagnosis':'', 'ICD Diagnosis':[],
        'Procedures ICD9':[], 'Procedures ICD10':[], 'Procedures Discharge':[]} for x in selected}
    with zipfile.ZipFile(ARCHIVE) as z:
        def rows(name):
            path, = [n for n in z.namelist() if Path(n).name == name]
            return list(csv.DictReader(io.TextIOWrapper(z.open(path))))
        mapping = pd.DataFrame(rows('lab_test_mapping.csv'))
        mapping['itemid'] = pd.to_numeric(mapping.itemid, errors='coerce')
        mapping['count'] = pd.to_numeric(mapping['count'])
        mapping['corresponding_ids'] = mapping.corresponding_ids.map(lambda x: ast.literal_eval(x) if x else [])
        mapping.to_pickle(out/'lab_test_mapping.pkl')
        for name,field,column in [('history_of_present_illness.csv','Patient History','hpi'),
                                 ('physical_examination.csv','Physical Examination','pe'),
                                 ('discharge_diagnosis.csv','Discharge Diagnosis','discharge_diagnosis')]:
            for r in rows(name):
                if r['hadm_id'] in cases: cases[r['hadm_id']][field] = r[column]
        for name,field,column in [('icd_diagnosis.csv','ICD Diagnosis','icd_diagnosis'),
                                 ('discharge_procedures.csv','Procedures Discharge','discharge_procedure')]:
            for r in rows(name):
                if r['hadm_id'] in cases: cases[r['hadm_id']][field].append(r[column])
        for r in rows('icd_procedures.csv'):
            if r['hadm_id'] in cases: cases[r['hadm_id']]['Procedures ICD'+r['icd_version']].append(int(r['icd_code']) if r['icd_version']=='9' else r['icd_code'])
        for r in rows('laboratory_tests.csv'):
            if r['hadm_id'] not in cases: continue
            c=cases[r['hadm_id']]; key=int(r['itemid'])
            assert key not in c['Laboratory Tests'], 'Duplicate laboratory measurement requires explicit policy'
            c['Laboratory Tests'][key]=r['valuestr']
            for field,col in [('Reference Range Lower','ref_range_lower'),('Reference Range Upper','ref_range_upper')]:
                c[field][key] = float(r[col]) if r[col] else None
        for r in rows('microbiology.csv'):
            if r['hadm_id'] in cases: cases[r['hadm_id']]['Microbiology'][int(r['test_itemid'])] = r['valuestr']
        for r in rows('radiology_reports.csv'):
            if r['hadm_id'] in cases:
                cases[r['hadm_id']]['Radiology'].append({'Modality':r['modality'],'Region':r['region'],
                     'Report':r['text'],'Exam Name':r['exam_name'],'Note ID':r['note_id']})
    assert all(c['Patient History'] and c['Radiology'] for c in cases.values())
    with (out/'cases.pkl').open('wb') as f: pickle.dump(cases,f)
    protocol = {'archive_sha256':digest,'split_sha256':hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
                'train':split['train'][:250],'holdout':split['holdout']}
    (out/'split.json').write_text(json.dumps(protocol,indent=2)+'\n')
    print('Prepared 250 training and 400 holdout cases; patient overlap: 0')

if __name__=='__main__': prepare()
