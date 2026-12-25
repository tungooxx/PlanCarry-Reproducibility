"""G0 direct plan-KV: causal training mask, native cache carry, tensor-only reset.
Coordinate convention adapted from Track1 memento_core.py: keep RoPE positions,
compact physical slots. No Memento, model download, or task solver.
Single unpadded sequence, full-attention decoder, inference-only mutable cache.
"""
import hashlib, os, tempfile
from dataclasses import dataclass,field
from pathlib import Path
import torch
from transformers.cache_utils import DynamicCache

@dataclass(frozen=True)
class Boundary:
    start:int
    end:int
    commit_end:int
    def __post_init__(self):
        if not all(type(x) is int for x in (self.start,self.end,self.commit_end)) or not 0<=self.start<self.end<self.commit_end:
            raise ValueError('invalid half-open receipt/plan boundary')

@dataclass
class State:
    cache:object=None
    positions:list=field(default_factory=list)
    next_pos:int=0

@dataclass
class Generation:
    ids:list
    terminated:bool
    stop_reason:str

def boundary_from_row(row):
    s=row['spans'];b=Boundary(*s['drop'],s['mask_from'])
    n=len(row['input_ids'])
    if not (s['public']==[0,b.start] and s['prior_commit']==[b.end,b.commit_end]
            and s['prior_body'][1]==b.commit_end and b.end<s['prior_body'][0]<b.commit_end
            and s['new_input'][0]==b.commit_end and b.commit_end<s['new_input'][1]<=n):
        raise ValueError('row boundary contract')
    if row['position_ids']!=list(range(n)):raise ValueError('invalid source logical positions')
    return b

def attention_mask(n,boundary=None,dtype=torch.float32,device='cpu'):
    if type(n) is not int or n<1 or not dtype.is_floating_point:raise ValueError('invalid mask shape or dtype')
    if boundary is not None and boundary.commit_end>=n:raise ValueError('boundary outside sequence')
    p=torch.arange(n,device=device)
    q,k=p[:,None],p[None,:]
    allowed=k<=q
    if boundary is not None:
        allowed &= ~((q>=boundary.commit_end)&(k>=boundary.start)&(k<boundary.end))
    return torch.zeros((1,1,n,n),device=device,dtype=dtype).masked_fill(~allowed[None,None],torch.finfo(dtype).min)

def training_batch(row,stage,device,dtype=torch.float32):
    if stage not in (1,2) or row['split']!='train' or 'labels' not in row:raise ValueError('training stage/row contract')
    b=boundary_from_row(row);ids=row['input_ids'];lab=row['labels'];n=len(ids);s=row['spans']
    if s.get('target_body')!=[s['new_input'][1],n] or len(lab)!=n:raise ValueError('target span contract')
    if any(v!=(ids[j] if any(lo<=j<hi for lo,hi in (s['prior_body'],s['target_body'])) else -100) for j,v in enumerate(lab)):
        raise ValueError('loss mask contract')
    return dict(input_ids=torch.tensor([ids],device=device,dtype=torch.long),
                labels=torch.tensor([lab],device=device,dtype=torch.long),
                position_ids=torch.tensor([row['position_ids']],device=device,dtype=torch.long),
                attention_mask=attention_mask(n,b if stage==2 else None,dtype,device),use_cache=False)

def validate(s):
    if type(s.next_pos) is not int or s.next_pos<0 or not all(type(p) is int and 0<=p<s.next_pos for p in s.positions) or s.positions!=sorted(set(s.positions)):
        raise ValueError('invalid logical positions')
    if s.cache is None:
        if s.positions or s.next_pos:raise ValueError('missing cache')
    else:
        if not s.positions or int(s.cache.get_seq_length())!=len(s.positions):raise ValueError('cache/position mismatch')
        for l in s.cache.layers:
            if l.keys is None or l.values is None or l.keys.shape!=l.values.shape or l.keys.shape[-2]!=len(s.positions):raise ValueError('inconsistent cache layer')

def check_model(model):
    c=model.config
    if getattr(c,'use_sliding_window',False) or any(x!='full_attention' for x in (getattr(c,'layer_types',None) or [])):
        raise ValueError('only full attention supported')
    if model.training:raise ValueError('runtime requires eval mode')

@torch.no_grad()
def advance(model,s,ids,positions=None,last_only=False):
    """Consumes s: HF DynamicCache mutates in-place. Use compact/load for branches."""
    check_model(model);validate(s)
    ids=list(ids)
    if not ids or not all(type(x) is int and 0<=x<model.config.vocab_size for x in ids):raise ValueError('invalid input ids')
    p=list(range(s.next_pos,s.next_pos+len(ids))) if positions is None else list(positions)
    if len(p)!=len(ids) or not all(type(x) is int for x in p) or p!=sorted(set(p)) or p[0]<s.next_pos:
        raise ValueError('invalid append logical positions')
    dev=model.get_input_embeddings().weight.device
    dtype=model.get_input_embeddings().weight.dtype
    if not dtype.is_floating_point:dtype=torch.float16
    n=len(s.positions);q=len(p)
    physical=torch.arange(n,n+q,device=dev)
    k=torch.arange(n+q,device=dev)
    a=torch.zeros((1,1,q,n+q),device=dev,dtype=dtype).masked_fill((k[None,:]>physical[:,None])[None,None],torch.finfo(dtype).min)
    c=s.cache if s.cache is not None else DynamicCache()
    from reader import route,enabled
    with route(enabled.get() or n<s.next_pos):
        z=model(input_ids=torch.tensor([ids],device=dev,dtype=torch.long),
            position_ids=torch.tensor([p],device=dev,dtype=torch.long),
            cache_position=physical,attention_mask=a,past_key_values=c,use_cache=True,
            logits_to_keep=1 if last_only else 0,return_dict=True)
    # Keep the consumed state object consistent with its mutated cache.
    s.cache=z.past_key_values;s.positions=s.positions+p;s.next_pos=p[-1]+1
    validate(s)
    return s,z.logits

def compact(s,boundary):
    validate(s)
    b=boundary
    if s.cache is None or s.next_pos!=b.commit_end or b.commit_end-1 not in s.positions:
        raise ValueError('compact only at committed plan boundary')
    keep=[i for i,p in enumerate(s.positions) if not b.start<=p<b.end]
    if not keep or len(keep)==len(s.positions):raise ValueError('nothing to evict or empty result')
    if sum(b.start<=p<b.end for p in s.positions)!=b.end-b.start:raise ValueError('receipt already partially removed')
    c=DynamicCache()
    for j,l in enumerate(s.cache.layers):
        t=torch.tensor(keep,device=l.keys.device,dtype=torch.long)
        c.update(l.keys.index_select(-2,t),l.values.index_select(-2,t),j)
    r=State(c,[s.positions[i] for i in keep],s.next_pos);validate(r)
    return r

def archived_commit(model,row):
    """Teacher-forced replay of a historical plan; not authentic original generation."""
    b=boundary_from_row(row)
    s,_=advance(model,State(),row['input_ids'][:b.commit_end],last_only=True)
    return s,b

def reader_suffix(row):
    boundary_from_row(row)
    lo,hi=row['spans']['new_input']
    return list(row['input_ids'][lo:hi])

def reprefill(model,row):
    """Matched retained IDs/positions, but without receipt-conditioned hidden states."""
    b=boundary_from_row(row)
    keep=list(range(b.start))+list(range(b.end,b.commit_end))
    s,_=advance(model,State(),[row['input_ids'][i] for i in keep],keep,last_only=True)
    return s

def generate(model,s,logits,eos_id,pad_id,cap):
    if type(cap) is not int or cap<=0 or eos_id==pad_id:raise ValueError('invalid decoding parameters')
    ids=[]
    for _ in range(cap):
        u=int(logits[0,-1].argmax())
        ids.append(u)
        s,logits=advance(model,s,[u],last_only=True)
        if u==eos_id:return s,Generation(ids,True,'eos')
        if u==pad_id:return s,Generation(ids,False,'pad')
    return s,Generation(ids,False,'cap')

def online_commit(model,row,eos_id,pad_id,tail_ids,cap):
    old=boundary_from_row(row)
    prefix=row['input_ids'][:row['spans']['prior_body'][0]]
    s,l=advance(model,State(),prefix,last_only=True)
    s,g=generate(model,s,l,eos_id,pad_id,cap)
    if not g.terminated:raise ValueError('prior plan generation incomplete: '+g.stop_reason)
    if tail_ids:s,_=advance(model,s,tail_ids,last_only=True)
    return s,Boundary(old.start,old.end,s.next_pos),g

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()

def save_bank(s,path,model_id):
    validate(s)
    if s.cache is None or not isinstance(model_id,str) or not model_id:raise ValueError('empty bank or identity')
    p=Path(path)
    if p.exists():raise FileExistsError(str(p))
    payload=dict(schema='direct-plan-kv-g0-v1',model=model_id,positions=list(s.positions),next_pos=s.next_pos,
                 layers=[(l.keys.detach().cpu().contiguous(),l.values.detach().cpu().contiguous()) for l in s.cache.layers])
    fd,tmp=tempfile.mkstemp(prefix=p.name+'.',suffix='.tmp',dir=p.parent);os.close(fd)
    try:
        torch.save(payload,tmp)
        # Atomic non-overwriting publication even if another writer races.
        os.link(tmp,p)
    finally:
        os.unlink(tmp)
    return sha(p)

def load_bank(model,path,model_id,expected_sha):
    check_model(model)
    if sha(path)!=expected_sha:raise ValueError('bank hash mismatch')
    b=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(b,dict) or set(b)!={'schema','model','positions','next_pos','layers'} or b['schema']!='direct-plan-kv-g0-v1' or b['model']!=model_id:
        raise ValueError('bank schema or identity mismatch')
    pos=b['positions'];nxt=b['next_pos'];layers=b['layers'];cfg=model.config
    if not isinstance(pos,list) or not pos or type(nxt) is not int or not all(type(x) is int and 0<=x<nxt for x in pos) or pos!=sorted(set(pos)):
        raise ValueError('bad bank positions')
    if not isinstance(layers,list) or len(layers)!=cfg.num_hidden_layers:raise ValueError('wrong layer count')
    d=getattr(cfg,'head_dim',None) or cfg.hidden_size//cfg.num_attention_heads
    base=model.get_base_model() if hasattr(model,'get_base_model') else model
    cache=DynamicCache();dtype=None
    for i,pair in enumerate(layers):
        if not isinstance(pair,(tuple,list)) or len(pair)!=2:raise ValueError('bad bank pair')
        k,v=pair
        if not isinstance(k,torch.Tensor) or not isinstance(v,torch.Tensor) or not k.dtype.is_floating_point or k.dtype!=v.dtype or k.shape!=v.shape or tuple(k.shape)!=(1,cfg.num_key_value_heads,len(pos),d):
            raise ValueError('bad bank tensor shape or dtype')
        if dtype is not None and k.dtype!=dtype:raise ValueError('mixed bank dtype')
        dtype=k.dtype
        if not torch.isfinite(k).all() or not torch.isfinite(v).all():raise ValueError('nonfinite bank')
        dev=base.model.layers[i].self_attn.k_proj.weight.device
        cache.update(k.to(dev),v.to(dev),i)
    s=State(cache,list(pos),nxt);validate(s)
    return s
