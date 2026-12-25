"""Public demonstration conversion. No new tasks or teacher-generated thoughts."""
import collections, hashlib, json, re, statistics, zipfile, os, concurrent.futures
from pathlib import Path
R=Path(__file__).resolve().parent
SRC=R/'source'
SEED=61208
MAX_TOKENS=4096
REV='a09a35458c702b33eeacc393d103063234e8bc28'
IPC_REV='19d6a8ad4b354328154a2cc1f1a95f7c09fa9db6'
AGENTBANK_REV='6d718ff70e64b6c82236b839075763a4d5187180'
DOMAINS=('transport','rovers','childsnack')
SYSTEM='You are an agent maintaining an ongoing procedural plan. Plans are intentions, not executed facts. Use actual observations to update your plan and preserve still-valid commitments. Do not invent observations or report unobserved completion.'
def msg(role,content): return dict(role=role,content=content)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stable(x): return hashlib.sha256((str(SEED)+'|'+str(x)).encode()).hexdigest()
def split_init(s):
    clean=re.sub(r';[^\n]*','',s)
    m=re.search(r'\(\s*:init\b',clean,re.I); assert m
    level=0
    for i in range(m.start(),len(clean)):
        if clean[i]=='(':level+=1
        elif clean[i]==')':
            level-=1
            if level==0:return clean[:m.start()]+clean[i+1:],clean[m.start():i+1]
    raise ValueError('unclosed init')
def ipc_example(domain,case,domain_path,problem_path,plan_path,minimum=8):
    from unified_planning.io import PDDLReader
    from unified_planning.shortcuts import SequentialSimulator
    reader=PDDLReader()
    problem=reader.parse_problem(str(domain_path),str(problem_path))
    plan=reader.parse_plan(problem,str(plan_path))
    actions=list(plan.actions);L=len(actions)
    if L<minimum:return None
    cut=L//2
    all_actions=['('+a.action.name+' '+' '.join(str(p) for p in a.actual_parameters)+')' for a in actions]
    initial,final={},{}
    with SequentialSimulator(problem=problem) as sim:
        state=sim.get_initial_state()
        for i,a in enumerate(actions):
            nxt=sim.apply(state,a)
            if nxt is None:raise ValueError('Invalid reference '+case+' at '+str(i))
            if i<cut:
                subs=dict(zip(a.action.parameters,a.actual_parameters))
                for e in a.action.effects:
                    f=e.fluent.substitute(subs)
                    if f not in initial:initial[f]=state.get_value(f)
                    final[f]=nxt.get_value(f)
            state=nxt
        if not sim.is_goal(state):raise ValueError('Reference fails native goal '+case)
    changes=[(str(f),str(initial[f]),str(final[f])) for f in initial if initial[f]!=final[f]]
    public,init=split_init(Path(problem_path).read_text())
    domain_text=re.sub(r';[^\n]*','',Path(domain_path).read_text())
    fmt='Use exact grounded PDDL action names and parameter order. Output only PLAN: followed by one parenthesized action per line.'
    p0='PLAN:\n'+'\n'.join(all_actions[:cut]);p1='PLAN:\n'+'\n'.join(all_actions[cut:])
    receipt='Execution result: all '+str(cut)+' committed actions executed successfully in order.\nObserved net changes from the native PDDL transition system:\n'+'\n'.join(f'{f}: {old} -> {new}' for f,old,new in sorted(changes))+'\nContinue the remaining task. '+fmt
    messages=[msg('system',SYSTEM),msg('user','PDDL domain and goal:\n'+domain_text+'\n'+public+'\n'+fmt),msg('user','Initial observed state:\n'+init+'\nPlan the first '+str(cut)+' actions toward the goal.'),msg('assistant',p0),msg('user',receipt),msg('assistant',p1)]
    return dict(id='ipc:'+case,case='ipc:'+case,source='IPC',family=domain,n_actions=L,action_types=sorted({a.action.name for a in actions}),cut=cut,native_goal=True,supervision='reference_plan_prefix_and_suffix',source_path=str(case),messages=messages)
def action_text(v):
    a=re.search(r'(?im)^\s*Action:\s*(.+)',v,re.S)
    return a.group(1).strip() if a else ''
def has_thought(v):
    return bool(re.search(r'(?ims)^\s*Thought:\s*(\S.*?)\s*^Action:',v)) and bool(action_text(v))
def recorded_example(name,row,holdouts):
    c=row.get('conversations') or []
    if len(c)<3 or c[0].get('from')!='human':return None
    if any(x.get('from') not in ('gpt','human') or not isinstance(x.get('value'),str) for x in c):return None
    case=str(row['id']);family=name;first=c[0]['value']
    if name=='alfworld':
        game=str(row.get('game_file',''))
        if '/train/' not in game or any(h in game for h in holdouts):return None
        case=game.split('/train/',1)[1];family=case.split('-',1)[0]
        if 'Your task is to:' not in first:return None
        initial,goal=first.rsplit('Your task is to:',1);goal=goal.strip()
    else:goal=first;initial=''
    ix=[i for i,v in enumerate(c) if v['from']=='gpt' and action_text(v['value']) and not re.match(r'(?is)^\s*(finish|submit|stop|exit|done)\s*(?:\W|$)',action_text(v['value']))]
    if len(ix)<8:return None
    candidates=[i for i in ix if has_thought(c[i]['value'])]
    pairs=[(i,j) for i,j in zip(candidates,candidates[1:]) if i>1 and any(v['from']=='human' for v in c[i+1:j])]
    pairs.sort(key=lambda ij:(abs(ix.index(ij[0])-len(ix)//2),ij[1]-ij[0],ij[0]))
    for i,j in pairs:
        hist=initial+'\n'+'\n'.join(('Recorded agent: ' if v['from']=='gpt' else 'Observation: ')+v['value'] for v in c[1:i])
        receipt='\n'.join(('Recorded agent: ' if v['from']=='gpt' else 'Observation: ')+v['value'] for v in c[i+1:j])
        prior=c[i]['value'];target=c[j]['value']
        if target in hist+prior+receipt or not hist.strip() or not receipt.strip():continue
        fmt='Continue this task using the original Thought: and Action: format. Use the actual recorded observations; do not assume future results.'
        m=[msg('system',SYSTEM),msg('user','Task:\n'+goal+'\n'+fmt),msg('user','Observed interaction history:\n'+hist),msg('assistant',prior),msg('user','New recorded execution feedback:\n'+receipt+'\n'+fmt),msg('assistant',target)]
        kinds=sorted({action_text(c[k]['value']).replace(chr(96),' ').strip().split()[0][:40] for k in ix if action_text(c[k]['value']).replace(chr(96),' ').strip()})
        return dict(id=name+':'+case,case=name+':'+case,source='ALFWorld' if name=='alfworld' else 'AgentBank',family=family,n_actions=len(ix),action_types=kinds,cut=ix.index(i)+1,native_goal=None,supervision='published_thought_action',source_path=case,source_id=row['id'],messages=m)
    return None
def tokenizer():
    from tokenizers import Tokenizer
    p=R.parent.parent/'TRACK1_MEMENTO_20261205/tokenizer_cache/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots'/REV/'tokenizer.json'
    return Tokenizer.from_file(str(p))
def render(t,m,gen=False):
    s=''.join('<|im_start|>'+v['role']+'\n'+v['content']+'<|im_end|>\n' for v in m)
    if gen:s+='<|im_start|>assistant\n'
    return t.encode(s,add_special_tokens=False).ids
def encode(t,row):
    m=row['messages'];assert [x['role'] for x in m]==['system','user','user','assistant','user','assistant']
    pub=render(t,m[:2]);old=render(t,m[:3]);writer=render(t,m[:3],True);commit=render(t,m[:4]);reader=render(t,m[:5],True);ids=render(t,m)
    chain=[pub,old,writer,commit,reader,ids]
    if not all(b[:len(a)]==a for a,b in zip(chain,chain[1:])):raise ValueError('token prefix mismatch')
    if not 0<len(pub)<len(old)<len(writer)<len(commit)<len(reader)<len(ids):raise ValueError('span order')
    if len(ids)>MAX_TOKENS:raise OverflowError(len(ids))
    assert 151645 in commit[len(writer):] and 151645 in ids[len(reader):]
    spans=dict(public=[0,len(pub)],drop=[len(pub),len(old)],prior_commit=[len(old),len(commit)],prior_body=[len(writer),len(commit)],mask_from=len(commit),new_input=[len(commit),len(reader)],target_body=[len(reader),len(ids)])
    labels=[-100]*len(ids)
    for lo,hi in (spans['prior_body'],spans['target_body']):labels[lo:hi]=ids[lo:hi]
    return {**{k:v for k,v in row.items() if k!='messages'},'input_ids':ids,'position_ids':list(range(len(ids))),'spans':spans,'labels':labels}
def write_jsonl(path,rs):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n' for r in rs))
def source_pairs(names,domain):
    root='benchmarks-'+IPC_REV+'/'
    ps=sorted(n for n in names if n.startswith(root+'solutions/'+domain+'/training/easy/') and n.endswith('.plan'))
    pairs=[];missing=[]
    for n in ps:
        pn=n.replace('/solutions/','/').replace('.plan','.pddl')
        if pn in names:pairs.append((n,pn))
        else:missing.append(n)
    return pairs,missing
def replay_cached(job):
    domain,case,dp,pp,pl=job
    cache=Path('/data/plancarry_stage1_ipc_native_61208/replay_cache')
    cache.mkdir(exist_ok=True)
    key=hashlib.sha256((case+'|'+sha(dp)+'|'+sha(pp)+'|'+sha(pl)).encode()).hexdigest()
    f=cache/(key+'.json')
    if f.exists():return json.loads(f.read_text())
    row=ipc_example(*job)
    assert row['native_goal']
    tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(row,ensure_ascii=False));os.replace(tmp,f)
    return row
def main():
    import pyarrow.parquet as pq
    t=tokenizer();holdouts=set(re.findall(r'[A-Za-z_]+-[A-Za-z0-9_-]+/trial_T[A-Za-z0-9_]+',(R.parent/'G16B_ZERO_SHOT_18_20261208/PUBLIC.json').read_text()))
    print('EXCLUDED_ALF_HOLDOUTS',sorted(holdouts),flush=True)
    pool=[];stats=collections.Counter();excluded=collections.Counter()
    def take(row):
        if row is None:return
        try:enc=encode(t,dict(row,split='train'))
        except OverflowError:excluded[(row['family'],'over_4096')]+=1;return
        pool.append((row,enc))
    zroot='benchmarks-'+IPC_REV+'/'
    native=Path('/data/plancarry_stage1_ipc_native_61208');native.mkdir(exist_ok=True)
    jobs=[];orphans=[]
    with zipfile.ZipFile(SRC/'ipc.zip') as z:
        names=set(z.namelist())
        for domain in DOMAINS:
            d=native/domain;d.mkdir(exist_ok=True)
            dp=d/'domain.pddl';dp.write_bytes(z.read(zroot+domain+'/domain.pddl'))
            pairs,missing=source_pairs(names,domain)
            stats[(domain,'raw')]+=len(pairs)+len(missing)
            for n in missing:
                excluded[(domain,'missing_original_problem')]+=1;orphans.append(n)
            for n,pn in pairs:
                case=n[len(zroot+'solutions/'):]
                acts=sum(l.strip().startswith('(') for l in z.read(n).decode().splitlines())
                if acts<8:excluded[(domain,'under_8_actions')]+=1;continue
                pp=d/Path(pn).name;pl=d/Path(n).name
                pp.write_bytes(z.read(pn));pl.write_bytes(z.read(n))
                jobs.append((domain,case,dp,pp,pl))
    print('IPC_PAIRED_JOBS',len(jobs),'MISSING_ORIGINAL',orphans,flush=True)
    failures=[]
    # Independent official plan replays; cache successful row conversions for retry.
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8,len(os.sched_getaffinity(0)))) as ex:
        futures={ex.submit(replay_cached,job):job for job in jobs}
        for j,f in enumerate(concurrent.futures.as_completed(futures),1):
            domain,case,*_=futures[f]
            try:row=f.result()
            except Exception as e:
                excluded[(domain,'native_replay_failed')]+=1;failures.append(dict(case=case,error=str(e)))
                print('SOURCE_REPLAY_EXCLUDED',case,str(e),flush=True)
                continue
            stats[(domain,'native_goal_verified')]+=1;take(row)
            if j%25==0 or j==len(jobs):print('IPC_REPLAY_PROGRESS',j,len(jobs),flush=True)
    (R/'IPC_SOURCE_EXCLUSIONS.json').write_text(json.dumps(dict(orphan_reference=orphans,replay_failures=failures),indent=2))
    ipc_n=len(pool)
    for name in ('intercode_bash','intercode_sql','alfworld'):
        for row in pq.read_table(SRC/(name+'.parquet')).to_pylist():
            stats[(name,'raw')]+=1
            x=recorded_example(name,row,holdouts)
            if x is None:excluded[(name,'ineligible_short_missing_thought_or_holdout')]+=1;continue
            take(x)
    alf=collections.defaultdict(list);other=[];seen=set()
    for pair in sorted(pool,key=lambda x:stable(x[0]['id'])):
        row=pair[0]
        if row['case'] in seen:
            excluded[(row['family'],'duplicate_case')]+=1;continue
        seen.add(row['case'])
        if row['source']=='ALFWorld':alf[row['family']].append(pair)
        else:other.append(pair)
    chosen=[]
    while len(chosen)<ipc_n and any(alf.values()):
        for k in sorted(alf):
            if alf[k] and len(chosen)<ipc_n:chosen.append(alf[k].pop(0))
    for k,v in alf.items():excluded[(k,'balanced_epoch_cap')]+=len(v)
    families=collections.defaultdict(list)
    for pair in other+chosen:families[pair[0]['family']].append(pair)
    train=[];val=[]
    for fam,pairs in sorted(families.items()):
        pairs.sort(key=lambda x:stable(x[0]['case']))
        nv=max(1,round(.1*len(pairs))) if len(pairs)>=10 else 0
        for i,(row,enc) in enumerate(pairs):
            dest=val if i<nv else train;split='validation' if i<nv else 'train'
            dest.append((dict(row,split=split),dict(enc,split=split)))
    assert train and val and len({r[0]['case'] for r in train+val})==len(train)+len(val)
    assert {'IPC','AgentBank','ALFWorld'}<={r[0]['source'] for r in train}
    report=dict(model='Qwen/Qwen2.5-7B-Instruct',revision=REV,seed=SEED,max_tokens=MAX_TOKENS,source_revisions={'IPC':IPC_REV,'AgentBank':AGENTBANK_REV},min_actions=8,ALF_cap=ipc_n,holdout_exclusions=sorted(holdouts),raw_counts={'|'.join(k):v for k,v in stats.items()},exclusions={'|'.join(k):v for k,v in excluded.items()},source_sha={p.name:sha(p) for p in SRC.glob('*') if p.is_file() and p.suffix in ('.zip','.parquet')},splits={})
    for name,rs in [('TRAIN',train),('VAL',val)]:
        write_jsonl(R/(name+'_MESSAGES.jsonl'),[r[0] for r in rs])
        write_jsonl(R/(name+'_ENCODED.jsonl'),[r[1] for r in rs])
        ll=[len(r[1]['input_ids']) for r in rs]
        report['splits'][name]=dict(rows=len(rs),sources=dict(collections.Counter(r[0]['source'] for r in rs)),families=dict(collections.Counter(r[0]['family'] for r in rs)),actions=[min(r[0]['n_actions'] for r in rs),max(r[0]['n_actions'] for r in rs)],tokens={'min':min(ll),'median':statistics.median(ll),'max':max(ll),'total':sum(ll)},target_tokens=sum(sum(x!=-100 for x in r[1]['labels']) for r in rs))
    report['files']={p.name:sha(p) for p in R.glob('*_*.jsonl')}
    (R/'DATA_REPORT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print('DATA_REPORT',json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
