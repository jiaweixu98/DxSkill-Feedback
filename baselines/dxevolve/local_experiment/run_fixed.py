"""Run upstream DxEvolve on fixed, patient-disjoint training and test sets.
No alternate agent implementation: uses native executor, clinical tools, feedback,
construct_experience and ExperienceStore. Case-level atomic checkpoints enable resume.
"""
if not __debug__:
    raise RuntimeError("Do not use -O: protocol validation requires assertions")

import argparse, copy, hashlib, json, os, pickle, random, re, sys, time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from local_experiment.settings import PROJECT, MODEL, REVISION, EMBEDDING, MAX_OUTPUT, ENDPOINT, WEIGHT_DTYPE, TOKENIZER
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(PROJECT/'src'))
os.environ.setdefault('DXEVOLVE_LAB_MAPPING',str(ROOT/'local_data/lab_test_mapping.pkl'))
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
os.environ.setdefault('HF_HUB_OFFLINE','1')

import numpy as np
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from agents.agent import build_agent_executor_ZeroShot
from tools.retrieve import ExperienceStore
from models.models import CustomLLM
from evaluate_cdm import get_feedback
from clinical_skill_loop.evaluation.diagnosis import score_response

TAGS={f'{role}_tag_{side}': (f'<|im_start|>{name}\n' if side=='start' else '<|im_end|>\n')
      for role,name in [('system','system'),('user','user'),('ai','assistant')] for side in ['start','end']}
CLINICAL_FIELDS=['Patient History','Physical Examination','Laboratory Tests','Microbiology',
                 'Reference Range Lower','Reference Range Upper','Radiology']

def digest(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def tree_hash(path):
    p=Path(path)
    return {str(f.relative_to(p)):digest(f) for f in sorted(p.rglob('*')) if f.is_file()}

def write(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n'); tmp.replace(path)

def dump(path,obj):
    path=Path(path); tmp=path.with_suffix('.pkl.tmp')
    with tmp.open('wb') as f: pickle.dump(obj,f)
    tmp.replace(path)

def read_pickle(path):
    with Path(path).open('rb') as f: return pickle.load(f)

class FrozenStore(ExperienceStore):
    def add_experience(self,*a,**kw): raise RuntimeError('Cannot update experience during testing')
    def save(self): raise RuntimeError('Cannot publish experience during testing')

def summary(records):
    by={}
    for label in ['appendicitis','cholecystitis','diverticulitis','pancreatitis']:
        rr=[r for r in records if r['pathology']==label]
        by[label]={'n':len(rr),'native_correct':sum(r['native_correct'] for r in rr),
                   'primary_correct':sum(r['primary_score']['correct'] for r in rr)}
    n=len(records)
    return {'cases':n,'native_correct':sum(r['native_correct'] for r in records),
            'native_accuracy':sum(r['native_correct'] for r in records)/n if n else None,
            'primary_correct':sum(r['primary_score']['correct'] for r in records),
            'primary_accuracy':sum(r['primary_score']['correct'] for r in records)/n if n else None,
            'statuses':dict(Counter(r['status'] for r in records)), 'by_class':by,
            'case_seconds':sum(r['elapsed_seconds'] for r in records),
            'llm_calls':sum(r['llm_calls'] for r in records),
            'usage':{k:sum(r['usage'].get(k,0) for r in records) for k in ['prompt_tokens','completion_tokens','total_tokens']}}

def run(args):
    context = 16384 if args.phase == "train" else 32768
    os.environ["DXEVOLVE_SERVER_CONTEXT"] = str(context)
    os.environ["DXEVOLVE_MAX_OUTPUT"] = str(MAX_OUTPUT)
    assert 0 <= args.shard < args.shards
    assert args.shards == (1 if args.phase == "train" else 4)
    os.chdir(ROOT)
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    split=json.loads((ROOT/'local_data/split.json').read_text())
    selected=split['train' if args.phase=='train' else 'holdout'][:args.limit]
    data=read_pickle(ROOT/'local_data/cases.pkl')
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    source_hashes={str(p.relative_to(ROOT)):digest(p) for d in ['agents','tools','models','evaluators','utils','local_experiment']
                   for p in (ROOT/d).glob('*.py') if d!='local_experiment' or p.name in ['run_fixed.py','prepare_data.py','settings.py','tokenizer.py']}
    source_hashes['shared_primary_scorer']=digest(PROJECT/'src/clinical_skill_loop/evaluation/diagnosis.py')
    protocol={'cohort':'confirmation400-matchedmix-seed20260924','phase':args.phase,'seed':args.seed,'model':MODEL,'revision':REVISION, 'enable_thinking':False, 'weight_dtype':WEIGHT_DTYPE, 'endpoint':ENDPOINT, 'engine_seed':0, 'embedding':EMBEDDING, 'embedding_revision':'d4aa6901d3a41ba39fb536a557fa166f842b0e09',
              'tokenizer_hashes':{n:digest(Path(TOKENIZER)/n) for n in ['tokenizer.json','tokenizer_config.json','chat_template.jinja'] if (Path(TOKENIZER)/n).exists()},
              'cases':selected,'archive_sha256':split['archive_sha256'],'split_sha256':split['split_sha256'],
              'source_hashes':source_hashes,'pubmed':False,'guidelines':False,'second_thought':False,
              'experience':True,'summarize_on_context_overflow':True,'context_window':context,
              'max_iterations':20,'max_tokens_per_call':MAX_OUTPUT,'temperature':0.1,'top_p':0.7,'top_k':50,
              'seed_policy':'request seed = run_seed * 1000000 + case_position * 100 + within_case_call',
              'memory':str(args.memory.resolve()) if args.memory else None,
              'memory_hashes':tree_hash(args.memory) if args.memory else None,
              'prepared_data':{p.name:digest(p) for p in (ROOT/'local_data').glob('*') if p.is_file()}}
    if (out/'protocol.json').exists():
        assert json.loads((out/'protocol.json').read_text())==protocol,'Resume protocol changed'
    else:
        tmp=out/f'protocol-{os.getpid()}.json'
        tmp.write_text(json.dumps(protocol,indent=2,ensure_ascii=False)+'\n')
        tmp.replace(out/'protocol.json')
    embeddings=HuggingFaceEmbeddings(model_name=EMBEDDING,
        model_kwargs={'device':'cpu'},encode_kwargs={'normalize_embeddings':True})
    llm=CustomLLM(model_name=MODEL,tags=TAGS,max_context_length=context,seed=args.seed,
                  use_vllm=True,model=None,generator=None,tokenizer=None)
    llm.load_model(MODEL)
    if args.phase=='holdout':
        assert args.memory and args.memory.is_dir()
        training_protocol = json.loads((args.memory.parents[2]/'protocol.json').read_text())
        assert training_protocol['phase'] == 'train'
        assert (training_protocol['model'], training_protocol['revision']) == (MODEL, REVISION), 'Do not import another model memory'
        assert training_protocol['cases'] == split['train']
        assert (args.memory.parents[2]/'audit.json').exists(), 'Audit the completed training run first'
        store=FrozenStore(embeddings=embeddings,persist_path=str(args.memory))
        assert store.vs is not None and store.vs.index.ntotal==250,'Need exactly 250 training experiences'
        training_ids={str(x['admission_id']) for x in split['train']}
        assert all(str(doc.metadata['admission_id']) in training_ids for doc in store.vs.docstore._dict.values())
    else: store=ExperienceStore(embeddings=embeddings)
    suffix=f'-shard{args.shard}' if args.shards>1 else ''
    assert args.phase=='holdout' or args.shards==1
    records=[]
    (out/'cases').mkdir(exist_ok=True)
    for i,item in enumerate(selected):
        if i % args.shards != args.shard: continue
        case_dir=out/'cases'/f'{i:04d}'; case_dir.mkdir(exist_ok=True)
        commit=case_dir/'record.json'
        if commit.exists():
            r=json.loads(commit.read_text()); assert r['admission_id']==str(item['admission_id'])
            assert r['artifacts']=={name:digest(case_dir/name) for name in r['artifacts']},'Committed artifact changed'
            if args.phase=='train':
                assert r['memory_hashes']==tree_hash(case_dir/'memory')
                store=ExperienceStore(embeddings=embeddings,persist_path=str(case_dir/'memory'))
                assert store.vs.index.ntotal==i+1
            records.append(r); continue
        started=time.time()
        aid=str(item['admission_id']); source=data[aid]
        # Only observations are passed into the agent/tools; evaluator-only labels stay outside.
        patient={k:copy.deepcopy(source[k]) for k in CLINICAL_FIELDS}
        llm.seed=args.seed*1000000+i*100
        request_log=case_dir/'requests.jsonl'
        llm.request_counter=len(request_log.read_text().splitlines()) if request_log.exists() else 0
        assert llm.request_counter<100,'Per-case seed namespace exhausted'
        os.environ['DXEVOLVE_REQUEST_LOG']=str(request_log)
        os.environ['DXEVOLVE_CALL_PHASE']='diagnosis'
        before_count=store.vs.index.ntotal if store.vs else 0
        executor=build_agent_executor_ZeroShot(patient=patient,llm=llm,
            lab_test_mapping_path=os.environ['DXEVOLVE_LAB_MAPPING'],logfile=None,
            max_context_length=context,tags=TAGS,include_ref_range=False,bin_lab_results=False,
            include_tool_use_examples=False,provide_diagnostic_criteria=False,summarize=True,
            model_stop_words=[],pubmed_api_key=None,use_pubmed=False,
            use_guidelines=False,use_experience_search=True,exp_store=store,embeddings=embeddings,
            summarize_observation=False,use_full_info=True)
        executor.verbose=False
        executor.max_execution_time=900
        if (case_dir/'solve.pkl').exists(): result=read_pickle(case_dir/'solve.pkl')
        else:
            result=executor.invoke({'input':patient['Patient History'].strip()})
            dump(case_dir/'solve.pkl',result)
        if (case_dir/'feedback.pkl').exists(): feedback=read_pickle(case_dir/'feedback.pkl')
        else:
            feedback=get_feedback(source,result,item['pathology'],correctness_only=args.phase=='holdout')
            dump(case_dir/'feedback.pkl',feedback)
        final_diagnosis=feedback.get('answers',{}).get('Diagnosis','') or ''
        # An explicit secondary metric: native final-diagnosis extraction followed by the
        # shared conservative single-label scorer. This is not native JSON format compliance.
        normalized=json.dumps({'diagnosis':final_diagnosis,'treatment':'Not evaluated by this diagnosis-only metric.'})
        primary=score_response(normalized,item['pathology'])
        native=bool(feedback['scores']['Gracious Diagnosis'])
        retrievals=store.get_records()
        if args.phase=='train':
            merged={**result,**feedback,'ground_truth':item['pathology'],'correct':native,
                    'message':feedback.get('message','')}
            os.environ['DXEVOLVE_CALL_PHASE']='experience_update'
            store=executor.agent.construct_experience(merged)
            assert store.vs is not None and store.vs.index.ntotal==before_count+1
            doc_id=store.vs.index_to_docstore_id[store.vs.index.ntotal-1]
            store.vs.docstore._dict[doc_id].metadata.update({'admission_id':aid,'patient_id':item['patient_id'],
                                                           'training_seed':args.seed,'training_position':i})
            store.persist_path=str(case_dir/'memory'); store.save()
            memory_hashes=tree_hash(case_dir/'memory')
        else:
            assert store.vs.index.ntotal==before_count==250
            assert tree_hash(args.memory)==protocol['memory_hashes'],'Frozen memory changed'
            memory_hashes=protocol['memory_hashes']
        write(case_dir/'retrievals.json',retrievals)
        requests=[json.loads(x) for x in request_log.read_text().splitlines()]
        usage=Counter()
        for r in requests:
            for k,v in (r['response'].get('usage') or {}).items():
                if isinstance(v,int): usage[k]+=v
        artifacts={p.name:digest(p) for p in case_dir.iterdir() if p.is_file() and p.name not in ['record.json','trace.log']}
        record={'position':i,'admission_id':aid,'patient_id':item['patient_id'],'pathology':item['pathology'],
                'status':'completed' if final_diagnosis else 'incomplete','native_correct':native,
                'primary_score':primary,'final_diagnosis':final_diagnosis,'elapsed_seconds':time.time()-started,
                'experience_count_before':before_count,'experience_count_after':store.vs.index.ntotal if store.vs else 0,
                'memory_hashes':memory_hashes,'artifacts':artifacts,'llm_calls':len(requests),'usage':dict(usage)}
        write(commit,record); records.append(record)
        write(out/f'summary{suffix}.json',summary(records))
        write(out/f'progress{suffix}.json',{'completed':len(records),'planned':len(selected),'phase':args.phase,'seed':args.seed,'unix':time.time()})
        print(f'PROGRESS {args.phase} seed={args.seed} {len(records)}/{len(selected)} native={sum(r["native_correct"] for r in records)}',flush=True)
    write(out/f'summary{suffix}.json',summary(records))
    if args.phase=='train':
        write(out/'frozen-memory.json',{'path':str(out/'cases'/f'{len(records)-1:04d}'/'memory'),
                                      'hashes':records[-1]['memory_hashes'],'experiences':len(records)})
    write(out/f'complete{suffix}.json',{'cases':len(records),'protocol_sha256':digest(out/'protocol.json'),
                              'summary_sha256':digest(out/f'summary{suffix}.json'),'finished_unix':time.time()})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--phase',choices=['train','holdout'],required=True)
    p.add_argument('--seed',type=int,choices=[0,1],required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--memory',type=Path)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--limit',type=int,default=100000)
    run(p.parse_args())
