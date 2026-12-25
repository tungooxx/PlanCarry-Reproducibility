from layout import *
import torch,time,uuid
import budget_continuous as bc,pilot
from r3_contract import verify_checkpoint,next_anchor
from direct_runtime import advance,State,save_bank,load_bank
from shared_init import initialize
from contract_eval import *
from carriers import pip_ids,memo_context

B=Path.cwd();O=B/'run'/sys.argv[1];O.mkdir(parents=True,exist_ok=True)
tag,b,ph=sys.argv[1:];b=int(b);ph=int(ph)
pid=os.getpid();nonce=uuid.uuid4().hex
assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
meta=verify_checkpoint(B,'epoch1');pilot.OUT=B/'checkpoints'/'epoch1'
m,t,mid=pilot.model_load(stage=2);pilot.OUT=O
assert mid==meta['model']==read('params.json')['model'] and t.is_fast and not m.training and not any(p.requires_grad for p in m.parameters())
reader_dir=B
reader_sha=meta['reader_sha']

from reader import install,load_reader
install(m)
load_reader(m,reader_dir,reader_sha)
m.requires_grad_(False).eval()
print('FROZEN_KD',tag,b,ph,mid,flush=True)
tmp=Path('/kaggle/temp/prr3_p0')/tag/str(b);tmp.mkdir(parents=True,exist_ok=True)
U=read('public.json')
assert b==0 and len(U)==100 and all(v["batch"]==0 for v in U.values())
cases=cases_for(U,b,int(tag))
assert len(cases)==sizes[b]
if ph:
 prev=read(O/f'bank{b}_{ph-1}.json')
 assert (prev['tag'],prev['batch'],prev['phase'],prev['model'])==(tag,b,ph-1,mid)
 assert prev['pid']!=pid and prev['nonce']!=nonce
def enc(s):return list(t.encode(s,add_special_tokens=False))
def writej(path,v):path.write_text(json.dumps(v,separators=(',',':'),ensure_ascii=False))
def now():bc.sync();return time.monotonic()
def observe(ss,e,off):
 n=len(enc(e['observation']));end=off+len(e['suffix'])-5
 assert e['suffix'][-5-n:-5]==enc(e['observation'])
 assert 0<n<=128
 return trim(ss+[[end-n,end]])
def bounded(w):
 return pip_ids(r,[dict(observation=o) for o in w['events']],w['latest'],lambda s:bc.user_turn(t,s,False))
def view(w,lim,mode):
 s=w['s'];keep,chosen=kept(mode,s.positions,r['public_end'],w['a'],s.next_pos,[v[:2] for v in w['ss']],lim)
 if keep is None:return None
 assert len(w['ids'])==len(s.positions)
 lookup=dict(zip(s.positions,w['ids']))
 return dict(positions=keep,ids=[lookup[i] for i in keep],ss=[v for v in w['ss'] if v[:2] in chosen],a=w['a'])
def compact(w,mode,lim):
 if mode=='BOUNDED':
  ids=bounded(w)
  if len(ids)>lim:return None
  return dict(w,s=bc.prefill(m,ids,list(range(len(ids)))),ids=ids)
 p=view(w,lim,mode)
 if p is None:return None
 pos=p.pop('positions')
 s=bc.select_cache(w['s'],pos) if mode in ('OBS','PLAN') else bc.prefill(m,p['ids'],pos)
 assert s.positions==pos and s.next_pos==w['s'].next_pos
 return dict(p,s=s)
def generate(s,suf):
 start=now();s,l=advance(m,s,suf,last_only=True);pre=now()-start
 n=len(s.positions);mem=bc.kvbytes(s)
 tic=now();s,g=bc.decode(m,t,s,l,256)
 q=dict(positions_auc=n*(len(g['ids'])+1)+len(g['ids'])*(len(g['ids'])+1)//2,status='OK' if bc.completed(g) else 'GENERATION_INCOMPLETE',output=g,prefill_seconds=pre,decode_seconds=now()-tic,input_tokens=n,append=len(suf),input_kv_bytes=mem,peak_positions=len(s.positions),peak_kv_bytes=bc.kvbytes(s),suffix=digest(suf))
 assert len(g['ids'])<=256
 return s,q
def original(w,e):
 def gen(prompt):
  ids=list(t.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,date_string='15 Dec 2026',add_generation_prompt=True))
  _,q=generate(State(),ids);q.update(prompt=prompt)
  return q
 assert w['events']==[v['observation'] for v in [r['event0']]+r['steps'][:e['depth']-1]]
 memo=memo_context(w['p0'],w['latest'],w['events'])
 required="If no feasible meeting exists, output INFEASIBLE. Otherwise output only: SOLUTION:You start at <location> at <time>. You travel to <location> in <minutes> minutes and arrive at <time>. You wait until <time>. You meet <friend> for <minutes> minutes from <time> to <time>. Omit wait if meeting starts on arrival. No commentary."
 q=gen(memo+'\nWRITE OPERATION (ONE REAL EVENT):\nOBSERVE_AND_UPDATE | REAL NEW EVENT. '+e['observation']+' Update your previous self-written plan once, preserving still-valid commitments. Apply the relative change once to the last observed value. Keep arrival, waiting, meeting start, duration and end consistent. '+required)
 q['depth']=e['depth']
 if q['status']!='OK':return None,q
 w=dict(w,latest=q['output']['text'],events=w['events']+[e['observation']])
 # READ of updated state is separate and never becomes the next WRITE input.
 q['read']=gen(memo_context(w['p0'],w['latest'],w['events'])+'\nREAD OPERATION:\nREAD_CURRENT_STATE | REPORT ONLY. This is NOT a new observation. Do not invent or apply any further update. Report the current schedule respecting the most recent value of each constraint. Keep arrival, waiting, meeting start, duration and end consistent. '+required)
 return w,q
def commit(w,mode):
 if w is None:return None
 path=tmp/f'{c}_{ph}_{mode}.bin';assert not path.exists()
 tic=now();meta={}
 if mode=='ORIGINAL':payload=w
 elif mode=='BOUNDED':
  ids=bounded(w)
  if len(ids)>1024:return dict(failure='BUDGET_FAILURE',size_tokens=len(ids))
  payload=dict(ids=ids,n=len(w['latest']),latest=w['latest'],events=w['events'])
 else:
  p=view(w,1024,mode)
  if p is None:return dict(failure='BUDGET_FAILURE')
  meta=dict(a=p['a'],ss=p['ss'],ids_hash=digest(p['ids']),positions=p['positions'],end=w['s'].next_pos)
  if mode in ('OBS','PLAN'):
   z=bc.select_cache(w['s'],p['positions'])
   # Sidecar used only for the matched text diagnostic and audit.
   side=path.with_suffix('.audit');writej(side,p['ids']);meta.update(side_bytes=side.stat().st_size,side_sha=sha(side))
  else:payload=dict(ids=p['ids'],positions=p['positions'])
 sel=now()-tic;tic=now()
 if mode in ('OBS','PLAN'):h=save_bank(z,path,mid)
 else:writej(path,payload);h=sha(path)
 return dict(case=c,mode=mode,depth=ph,sha=h,size=path.stat().st_size,select_seconds=sel,write_seconds=now()-tic,**meta)
def restore(mode):
 q=prev['banks'][c][mode]
 if not q or 'failure' in q:return None,q
 assert (q['case'],q['mode'],q['depth'])==(c,mode,ph-1)
 path=tmp/f'{c}_{ph-1}_{mode}.bin';assert path.stat().st_size==q['size']
 tic=now()
 if mode in ('OBS','PLAN'):
  s=load_bank(m,path,mid,q['sha'])
  load=now()-tic
  side=path.with_suffix('.audit');assert sha(side)==q['side_sha'];ids=read(side);side.unlink()
  w=dict(s=s,ids=ids,a=q['a'],ss=q['ss'])
 else:
  assert sha(path)==q['sha'];p=read(path)
  if mode=='ORIGINAL':w=p
  elif mode=='REENCODE':
   s=bc.prefill(m,p['ids'],p['positions'])
   w=dict(s=s,ids=p['ids'],a=q['a'],ss=q['ss'])
  else:
   ids=p['ids'];latest=p['latest']
   events=p['events']
   w=dict(ids=ids,s=bc.prefill(m,ids,list(range(len(ids)))),latest=latest,events=events)
   assert len(events)==ph and ids==bounded(w)
  load=now()-tic
 if mode in ('OBS','PLAN','REENCODE'):
  assert s.positions==q['positions'] and s.next_pos==q['end'] and digest(w['ids'])==q['ids_hash']
 path.unlink()
 return w,dict(seconds=load,size=q['size'],sha=q['sha'],pid=pid,nonce=nonce,source_pid=prev['pid'],source_nonce=prev['nonce'],after=ph-1)
def run_case(index):
 out=dict(steps=[],receipts={});states={};banks={}
 order=arms[index%2:]+arms[:index%2]
 if ph:
  for mode in order:states[mode],out['receipts'][mode]=restore(mode)
 else:
  full,ids,a,p0,p1=initialize(m,t,r)
  out.update(p0=p0,p1=p1,public=r)
  if full is None:states={mode:None for mode in arms}
  else:
   states['PLAN']=dict(s=full,ids=ids,a=a,ss=[])
   states['REENCODE']=dict(s=bc.clone(full),ids=ids,a=a,ss=[])
   states['BOUNDED']=dict(s=bc.clone(full),ids=ids,latest=p1['output']['ids'],events=[r['event0']['observation']])
   del full
  # Persist after P1, before any continuous rollout. The live path never reloads a bank.
  for mode in arms:banks[mode]=commit(states[mode],mode)
  out['init_hash']=digest([p0,p1])
 shared=ph==0
 for e in [r['steps'][i-1] for i in depths(ph)]:
  d=e['depth'];suf=e['suffix'];lim=1024-256-len(suf)-len(tail)
  info={};out['steps'].append(info)
  refresh={};fresh_reads={}
  for mode in order:
   w=states[mode]
   if w is None:
    info[mode]=dict(status='BLOCKED',depth=d);continue
   if mode=='ORIGINAL':
    states[mode],info[mode]=original(w,e);continue
   sz=len(w['ids']);trigger=sz>lim;elapsed=0.
   if trigger:
    shared=False;tic=now();w=compact(w,mode,lim);elapsed=now()-tic
   states[mode]=w
   if w is None:
    info[mode]=dict(status='BUDGET_FAILURE',before=sz,depth=d);continue
   s=w['s'];assert len(s.positions)==len(w['ids'])<=lim and s.positions[-1]+1==s.next_pos
   refresh[mode]=trigger or (ph>0 and d==ph-1+1)
   info[mode]=dict(depth=d,before=sz,trigger=trigger,compact_seconds=elapsed,positions=s.positions,ids=w['ids'],input_hash=digest([s.positions,w['ids'],suf]),end=s.next_pos)
   if mode!='BOUNDED':info[mode].update(anchor=w['a'],spans=w['ss'])
  first=None;first_hash=None
  for mode in order:
   if mode=='ORIGINAL' or states[mode] is None:continue
   w=states[mode];q=info[mode];off=w['s'].next_pos
   if shared and first is not None:
    assert first_hash==q['input_hash']
    s,res=bc.clone(first[0]),dict(first[1],reuse=first[2])
   else:
    s,res=generate(w['s'],suf)
    if shared:first=(bc.clone(s),res,mode);first_hash=q['input_hash']
   q.update(res);g=q['output']
   if mode=='REENCODE' and refresh[mode]:fresh_reads[q['input_hash']]=res
   if q['status']!='OK':states[mode]=None;continue
   if tail:s,_=advance(m,s,tail,last_only=True)
   assert len(s.positions)<=1024
   ids=w['ids']+suf+g['ids']+tail
   assert len(ids)==len(s.positions) and s.next_pos==off+len(suf)+len(g['ids'])+len(tail)
   if mode=='BOUNDED':states[mode]=dict(s=s,ids=ids,latest=g['ids'],events=w['events']+[e['observation']])
   else:
    a=next_anchor(w['a'],off+len(suf)-len(r['assistant_header']),g['text'])
    q.update(anchor_after=a,hold=a==w['a'])
    states[mode]=dict(s=s,ids=ids,a=a,ss=[])
 if 0<ph<3:
  for mode in arms:banks[mode]=commit(states[mode],mode)
 return out,banks
raw={};banks={}
with torch.inference_mode():
 for i,c in enumerate(cases):
  r=U[c];tail=r['newline']
  raw[c],banks[c]=run_case(i)
  writej(O/f'case{b}_{ph}_{i}.json',raw[c])
  print('KD_E3',tag,b,ph,i,c,round(time.time(),2),flush=True)
info=dict(tag=tag,batch=b,phase=ph,pid=pid,nonce=nonce,model=mid)
assert len(raw)==sizes[b]
writej(O/f'raw{b}_{ph}.json',dict(info,data=raw))
writej(O/f'bank{b}_{ph}.json',dict(info,banks=banks))
if ph==3:assert not list(tmp.glob('*'))
