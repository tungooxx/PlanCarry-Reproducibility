from reader import route
from direct_runtime import Generation
from transformers.cache_utils import DynamicCache
U=read('inputs.json')
cases=sorted(U['d2'])[int(tag)::2]
dest=Path('/kaggle/working/run')/tag
dest.mkdir(parents=True,exist_ok=True)
def emit(record):
 with (dest/'result.jsonl').open('a') as f:f.write(json.dumps(record,separators=(',',':'))+'\n')
def decode_batch(buf,active):
 if not buf:return
 # Each suffix and its first decision were evaluated alone. Left-pad KV only for remaining tokens.
 n=max(len(s.positions) for s,l,h in buf)
 cache=DynamicCache()
 for j in range(len(buf[0][0].cache.layers)):
  def cat(field):
   xs=[getattr(s.cache.layers[j],field) for s,l,h in buf]
   return torch.cat([torch.nn.functional.pad(x,(0,0,n-x.shape[-2],0)) for x in xs])
  cache.update(cat('keys'),cat('values'),j)
 dev=buf[0][1].device;dtype=m.get_input_embeddings().weight.dtype
 pos=torch.tensor([[s.next_pos] for s,l,h in buf],device=dev)
 pads=torch.tensor([n-len(s.positions) for s,l,h in buf],device=dev)
 seq=[[] for _ in buf];done=[False]*len(buf)
 logits=torch.stack([l for s,l,h in buf])
 for k in range(256):
  token=logits.argmax(-1)
  for i,v in enumerate(token.tolist()):
   if not done[i]:
    seq[i].append(v);done[i]=v in (t.eos_token_id,t.pad_token_id)
  if all(done) or k==255:break
  mask=torch.zeros((len(seq),1,1,n+k+1),device=dev,dtype=dtype)
  mask.masked_fill_(torch.arange(n+k+1,device=dev)[None,None,None,:]<pads[:,None,None,None],torch.finfo(dtype).min)
  with route(active):
   z=m(input_ids=token[:,None],position_ids=pos+k,cache_position=torch.tensor([n+k],device=dev),attention_mask=mask,past_key_values=cache,use_cache=True,logits_to_keep=1,return_dict=True)
  cache=z.past_key_values;logits=z.logits[:,0]
 for ids,(s,l,h) in zip(seq,buf):
  eos=ids[-1]==t.eos_token_id
  g=pilot.generation(t,Generation(ids,eos,'eos' if eos else 'pad' if ids[-1]==t.pad_token_id else 'cap'))
  outputs[h]=g
  emit(dict(hash=h,output=g,reader=active,first_token_logp=probs[h],input_tokens=len(s.positions)))
 buf.clear()
outputs={};probs={};bufs={True:[],False:[]};pending=set()
def enqueue(key,state,suf,h):
 if h in outputs or h in pending:return
 active=key in ('A','B')
 assert (len(state.positions)<state.next_pos)==active
 state,l=advance(m,state,suf,last_only=True)
 assert len(state.positions)+257<=1024
 l=l[0,-1].clone();lp=l.float().log_softmax(0)
 probs[h]={name:float(lp[t.encode(name,add_special_tokens=False)[0]]) for name in ('INFEASIBLE','SOLUTION:')}
 pending.add(h);buf=bufs[active];buf.append((state,l,h))
 if len(buf)>=16:decode_batch(buf,active)
def flush():
 for a,bf in bufs.items():decode_batch(bf,a)
def sig(key,ids,pos,suf):return digest([key,ids,pos,suf])
with torch.inference_mode():
 refs={};records={}
 for c in cases:
  x=U['d2'][c]
  for key,(ids,pos) in x['contexts'].items():
   for i,suf in enumerate(x['suffix']):
    h=sig(key,ids,pos,suf);outputs[h]=dict(ids=U['old'][c]) if key=='G' and i==0 else {}
    refs[h]=[c,key,i]
 for i,c in enumerate(cases):
  x=U['d2'][c];records[c]={}
  for key,(ids,pos) in x['contexts'].items():
   if key=='A':
    s=State()
    for j,block in enumerate(x['blocks']):
     for seg in ([[v] for v in block] if j in (1,4,7) else [block]):
      if seg:s,_=advance(m,s,seg,last_only=True)
    s=bc.select_cache(s,pos)
   else:s=bc.prefill(m,ids,pos if pos is not None else list(range(len(ids))))
   for variant,suf in x['tasks'].items():
    h=sig(key,ids,pos,suf);records[c][key+'_'+variant]=h
    if h not in pending and h not in outputs:enqueue(key,bc.clone(s),suf,h)
  if i%4==0:print('D2',tag,i,len(pending),flush=True)
 flush()
 assert all(h in outputs for row in records.values() for h in row.values())
 emit(dict(d2=records,reused=refs))
 # Match D2 sharding for both cohorts, including the excluded D1 case.
 paths={k:v for k,v in U['roll'].items() if k.split(':')[1] in cases or (k.split(':')[1] not in U['d2'] and int(tag)==1)}
 for depth in range(2,11):
  group={}
  for name,w in paths.items():
   if w.get('stop'):continue
   suf=w['suf'][depth-2];limit=1024-256-len(suf)-len(w['tail'])
   ids=w['ids'];trigger=len(ids)>limit
   if trigger:ids=w['prompts'][depth-2]+w['last']+w['tail']
   if len(ids)>limit:
    emit(dict(case=name,depth=depth,status='BUDGET_FAILURE',size=len(ids),limit=limit));w['stop']=True;continue
   h=sig('G',ids,None,suf)
   group[name]=(h,ids,suf,trigger)
   if h not in outputs and h not in pending:
    enqueue('G',bc.prefill(m,ids,list(range(len(ids)))),suf,h)
  flush()
  for name,(h,ids,suf,trigger) in group.items():
   w=paths[name];g=outputs[h];assert g.get('ids')
   w['last']=g['ids'];w['ids']=ids+suf+w['last']+w['tail'];w['stop']=not g.get('terminated',True)
   emit(dict(case=name,depth=depth,hash=h,trigger=trigger,status='GENERATION_INCOMPLETE' if w['stop'] else 'OK'))
  print('G',tag,depth,len(group),len(pending),flush=True)
 emit(dict(finished=True,trajectories=len(paths),d2_cases=len(cases),new=len(pending)))

