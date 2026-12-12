"""Verify complete coverage, immutable memories, seeds, artifacts and scoring."""
import argparse, hashlib, json, os, pickle, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
from local_experiment.settings import PROJECT, MODEL, REVISION, MAX_OUTPUT, WEIGHT_DTYPE
sys.path.insert(0,str(PROJECT/'src'))
from clinical_skill_loop.evaluation.diagnosis import score_response

def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def tree(p):
    p=Path(p);return {str(f.relative_to(p)):digest(f) for f in sorted(p.rglob('*')) if f.is_file()}
def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)

def publish_summary(path, stats):
    # Completed workers bind the exact summary bytes in complete*.json.
    # Verify existing summaries without changing their serialization/hash.
    if path.exists():
        assert read(path)==stats, 'Existing summary disagrees with case records'
    else:
        write(path,stats)

def verify_completion_markers(run, expected_cases, training):
    names=['complete.json'] if training else [f'complete-shard{i}.json' for i in range(4)]
    assert {p.name for p in run.glob('complete*.json')}==set(names)
    count=0
    for name in names:
        marker=read(run/name)
        assert marker['protocol_sha256']==digest(run/'protocol.json')
        assert marker['summary_sha256']==digest(run/name.replace('complete','summary',1))
        count+=marker['cases']
    assert count==expected_cases

def aggregate(rr):
    n=len(rr)
    return {'cases':n,'native_correct':sum(r['native_correct'] for r in rr),
            'native_accuracy':sum(r['native_correct'] for r in rr)/n,
            'primary_correct':sum(r['primary_score']['correct'] for r in rr),
            'primary_accuracy':sum(r['primary_score']['correct'] for r in rr)/n,
            'statuses':dict(Counter(r['status'] for r in rr)),
            'by_class':{k:{'n':sum(r['pathology']==k for r in rr),
                 'native_correct':sum(r['native_correct'] for r in rr if r['pathology']==k),
                 'primary_correct':sum(r['primary_score']['correct'] for r in rr if r['pathology']==k)}
                 for k in ['appendicitis','cholecystitis','diverticulitis','pancreatitis']},
            'llm_calls':sum(r['llm_calls'] for r in rr),
            'case_seconds':sum(r['elapsed_seconds'] for r in rr),
            'usage':{k:sum(r['usage'].get(k,0) for r in rr) for k in ['prompt_tokens','completion_tokens','total_tokens']}}

def audit(run):
    p=read(run/'protocol.json');split=read(ROOT/'local_data/split.json')
    assert p['context_window'] == (16384 if p['phase']=='train' else 32768)
    assert (p['model'],p['revision']) == (MODEL,REVISION)
    assert p['max_tokens_per_call'] == MAX_OUTPUT and p['enable_thinking'] is False
    training=p['phase']=='train'; expected=split['train'] if training else split['holdout']
    assert len(expected)==(250 if training else 400)
    assert p['cases']==expected
    verify_completion_markers(run,len(expected),training)
    assert p['pubmed'] is False and p['guidelines'] is False and p['experience'] is True
    assert p['seed'] in [0,1]
    assert not ({r['patient_id'] for r in split['train']} & {r['patient_id'] for r in split['holdout']})
    for name,h in p['source_hashes'].items():
        f=PROJECT/'src/clinical_skill_loop/evaluation/diagnosis.py' if name=='shared_primary_scorer' else ROOT/name
        assert digest(f)==h, f'Code changed: {name}'
    for name,h in p['prepared_data'].items(): assert digest(ROOT/'local_data'/name)==h
    rr=[];training_ids={str(x['admission_id']) for x in split['train']}
    for i,item in enumerate(expected):
        d=run/'cases'/f'{i:04d}';r=read(d/'record.json');rr.append(r)
        assert (r['position'],r['admission_id'],r['patient_id'],r['pathology']) == (i,str(item['admission_id']),item['patient_id'],item['pathology'])
        for name,h in r['artifacts'].items():assert digest(d/name)==h, f'Artifact mismatch: {d/name}'
        requests=[json.loads(x) for x in (d/'requests.jsonl').read_text().splitlines()]
        assert len(requests)==r['llm_calls']
        for j,q in enumerate(requests):
            assert q['seed']==p['seed']*1000000+i*100+j
            assert q['parameters']=={'temperature':0.1,'top_p':0.7,'extra_body':{'top_k':50,'chat_template_kwargs':{'enable_thinking':False}}}
            assert 0<q['max_tokens']<=MAX_OUTPUT
        updates=[q for q in requests if q['phase']=='experience_update']
        assert len(updates)==(1 if training else 0), 'Unexpected experience update calls'
        for q in requests:
            assert q['phase'] in ['diagnosis','experience_update']
            assert q['response']['choices'][0]['message']['content'] is not None
        feedback=pickle.load((d/'feedback.pkl').open('rb'))
        assert r['native_correct']==bool(feedback['scores']['Gracious Diagnosis'])
        norm=json.dumps({'diagnosis':feedback.get('answers',{}).get('Diagnosis','') or '',
                         'treatment':'Not evaluated by this diagnosis-only metric.'})
        assert r['primary_score']==score_response(norm,item['pathology'])
        for ret in read(d/'retrievals.json'):
            for doc in ret['results']:
                assert str(doc['admission_id']) in training_ids,'Non-training retrieval'
                if training: assert doc['training_position']<i,'Future training leakage'
        if training:
            assert r['experience_count_before']==i and r['experience_count_after']==i+1
            assert tree(d/'memory')==r['memory_hashes']
        else:
            assert r['experience_count_before']==r['experience_count_after']==250
            assert r['memory_hashes']==p['memory_hashes']
    assert len(list((run/'cases').glob('*/record.json')))==len(expected)
    if not training: assert tree(p['memory'])==p['memory_hashes']
    frozen=run/'cases/0249/memory' if training else Path(p['memory'])
    store, index=pickle.load((frozen/'index.pkl').open('rb'))
    ids=[store._dict[index[j]].metadata for j in range(len(index))]
    assert len(ids)==250
    assert [str(d['admission_id']) for d in ids]==[str(x['admission_id']) for x in split['train']]
    assert [d['training_position'] for d in ids]==list(range(250))
    assert len({d['training_seed'] for d in ids})==1
    if training: assert {d['training_seed'] for d in ids}=={p['seed']}
    stats=aggregate(rr)
    publish_summary(run/'summary.json',stats)
    result={'verified_cases':len(rr),'phase':p['phase'],'seed':p['seed'],'patient_overlap':0,
            'memory_experiences':250,'memory_training_seed':ids[0]['training_seed'],
            'holdout_memory_unchanged':not training,'experience_update_calls':250 if training else 0,
            'protocol_sha256':digest(run/'protocol.json'),'summary_sha256':digest(run/'summary.json'),
            'records':{f'cases/{i:04d}/record.json':digest(run/'cases'/f'{i:04d}'/'record.json') for i in range(len(rr))}}
    write(run/'audit.json',result)
    print(json.dumps({'run':run.name,**stats}),flush=True)
    return stats,result

def all_runs(root):
    rows=[]
    for t in [0,1]:
        audit(root/f'train-seed{t}')
        for s in [0,1]:
            stats,evidence=audit(root/f'holdout-train{t}-infer{s}')
            assert evidence['memory_training_seed']==t
            rows.append({'training_seed':t,'inference_seed':s,**stats})
    write(root/'results.json',{'training_cases_per_seed':250,'holdout_cases_per_evaluation':400,
        'training_seeds':[0,1],'inference_seeds':[0,1],'evaluations':rows,
        'native_mean_accuracy':sum(r['native_accuracy'] for r in rows)/4,
        'normalized_primary_mean_accuracy':sum(r['primary_accuracy'] for r in rows)/4,
        'independent_holdout_patients':400})
    text=['# DxEvolve, frozen 250 training / confirmation 400, 32K','',
          f'Model: {MODEL}, official {WEIGHT_DTYPE}, thinking disabled. Two independent learned experience stores.',
          'PubMed, guideline retrieval and per-step observation summaries disabled. Native experience learning/retrieval retained.',
          'Native accuracy uses DxEvolve Gracious Diagnosis. Secondary primary accuracy applies the shared conservative single-label rule to the native extracted final diagnosis; it does not test JSON format compliance.',
          '', '| Training seed | Inference seed | Native correct | Native accuracy | Primary accuracy |',
          '| --- | --- | --- | --- | --- |']
    for r in rows:text.append(f'| {r["training_seed"]} | {r["inference_seed"]} | {r["native_correct"]}/400 | {r["native_accuracy"]:.2%} | {r["primary_accuracy"]:.2%} |')
    text+=['',f'Native mean: {sum(r["native_accuracy"] for r in rows)/4:.3%}.',
           'All runs use the same 400 patients; repeated inference is not additional independent patient data.',
           'See protocol.json, serving manifests, requests.jsonl, immutable per-case memories and audit.json in each run.']
    (root/'REPORT.md').write_text('\n'.join(text)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--all',action='store_true');a=p.parse_args()
    if a.all: all_runs(a.run)
    else:audit(a.run)
