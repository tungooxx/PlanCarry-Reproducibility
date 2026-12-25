"""Offline S1 teacher. Only train rows, no probes, no persistent teacher cache."""
import hashlib, json, os
from pathlib import Path
import torch
from segments import split_row
from memory_loss import select_targets

def content(row, j, special):
    """Absolute positions inside native plan/action payload, never change CE."""
    lo,hi = row['assistant_spans'][j]
    ids = row['input_ids']
    source = row.get('source')
    if source is not None:
        if ids[hi-2:hi]!=[151645,198]:
            raise ValueError('unexpected assistant terminator')
        hi -= 2
        if source=='IPC' and ids[lo:lo+2]==[94079,510]:  # PLAN + colon/newline
            lo += 2
        elif source in ('AgentBank','ALFWorld') and ids[lo:lo+2]==[84169,25]:
            marks = [i for i in range(lo,hi-1) if ids[i:i+2]==[2512,25]]
            if len(marks)!=1:
                return []
            lo = marks[0]+2  # after Action:
            if source=='AgentBank':
                if (ids[lo:lo+2]!=[715,73594] or ids[lo+2] not in (3544,46216)
                        or ids[lo+3]!=198 or ids[hi-1]!=73594):
                    return []  # ambiguous unfenced action, CE/state only
                lo += 4
                hi -= 1
        else:
            raise ValueError('unknown S2.1 response format')
    return [i for i in range(lo,hi) if ids[i] not in special and ids[i] not in (198,715,73594)]

def layout(row, special):
    if row.get('split') != 'train' or 'obs_keep' in row:
        raise ValueError('requires unmodified S2.1 train rows')
    ids = row['input_ids']
    pos, body, result = [], [], {}
    for j,seg in enumerate(split_row(row)):
        start,end = seg['start'],seg['end']
        span = content(row,j,special)
        if body and len(pos)<start:
            result[j] = dict(positions=pos, body=body,
                eligible=[t-row['assistant_spans'][j][0] for t in span])
        pos = pos + list(range(start,end))
        if seg['drop'] is not None:
            a,b = seg['drop']
            pos = [p for p in pos if not a<=p<b]
            body = span
            assert set(body)<=set(pos)
    return result

def hidden(model,row,positions):
    # Bare Qwen2 decoder with the already injected LoRA layers. A fresh
    # contiguous physical sequence and original absolute RoPE coordinates.
    device = model.get_input_embeddings().weight.device
    pos = torch.tensor(positions,device=device)
    x = torch.tensor(row['input_ids'],device=device)[pos]
    return model.model(input_ids=x[None],position_ids=pos[None],
        cache_position=torch.arange(len(pos),device=device),
        use_cache=False,return_dict=True).last_hidden_state[0]

@torch.no_grad()
def generate(teacher,row,special,limit=None):
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('teacher must be frozen in eval mode')
    model = teacher.get_base_model() if hasattr(teacher,'peft_config') else teacher
    plan = layout(row,special)
    limit = min(limit or model.config.max_position_embeddings,model.config.max_position_embeddings)
    segments = split_row(row)
    valid = [j for j in plan if segments[j]['end']<=limit and plan[j]['eligible']]
    if not valid:
        return {}
    out = {}
    device = model.get_input_embeddings().weight.device
    with torch.autocast('cuda',dtype=torch.float16,enabled=device.type=='cuda',cache_enabled=False):
        full = hidden(model,row,list(range(segments[max(valid)]['end'])))
        for j in valid:
            spec,seg = plan[j],segments[j]
            start,end = seg['start'],seg['end']
            reduced = hidden(model,row,spec['positions']+list(range(start,end)))
            offset = start-len(spec['positions'])
            lo,hi = row['assistant_spans'][j]
            chunks = []
            for k in range(0,hi-lo,32):
                a,b = lo+k,min(lo+k+32,hi)
                f = model.lm_head(full[a-1:b-1])
                r = model.lm_head(reduced[a-1-offset:b-1-offset])
                y = torch.tensor(row['labels'][a:b],device=device)
                t = select_targets(f,r,y,[i-k for i in spec['eligible'] if k<=i<k+b-a])
                t['indices'] += k
                chunks.append(t)
            out[j] = dict(positions=spec['positions'],body=spec['body'],
                          **{key:torch.cat([c[key] for c in chunks]) for key in chunks[0]})
            del reduced
    return out

def fingerprint(row,meta):
    values = [meta,{k:row.get(k) for k in ('id','source','split','input_ids','position_ids','labels',
                                           'assistant_spans','holds','boundaries')},layout(row,set(meta['special']))]
    return hashlib.sha256(json.dumps(values,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_targets(path,row,meta,targets):
    tmp = path.with_suffix('.tmp')
    torch.save(dict(key=fingerprint(row,meta),targets=targets),tmp)
    os.replace(tmp,path)
    return digest(path)

def load_targets(path,row,meta,expected):
    if digest(path)!=expected:
        raise ValueError('damaged KD payload')
    data = torch.load(path,map_location='cpu',weights_only=True)
    if data['key']!=fingerprint(row,meta):
        raise ValueError('teacher or trajectory changed')
    plan = layout(row,set(meta['special']))
    valid = {j for j,s in plan.items() if s['eligible'] and row['assistant_spans'][j][1]<=meta['limit']}
    if set(data['targets'])!=valid:
        raise ValueError('incorrect KD coverage')
    for j,t in data['targets'].items():
        s = plan[j]
        idx = t['indices'].tolist()
        if (s['positions']!=t['positions'] or s['body']!=t['body'] or
            idx!=sorted(set(idx)) or not set(idx)<=set(s['eligible']) or
            t['ids'].shape!=(len(idx),32) or t['p'].shape!=(len(idx),33) or
            t['w'].shape!=(len(idx),) or not ((t['w']>0)&(t['w']<=1)).all() or
            not (t['p']>0).all() or not torch.allclose(t['p'].sum(1),torch.ones(len(idx)))):
            raise ValueError('misaligned or invalid KD target')
    return data['targets']
