"""Observational teacher/reference matching. Never changes KD target weights."""
import hashlib
import torch

def exact_status(pred, gold):
    if len(gold)<2 or gold[-2:]!=[151645,198] or 151645 in gold[:-2]:
        return 'unknown'
    if len(pred)!=len(gold)-1:return 'unknown'
    return 'exact' if pred==gold[:-1] else 'mismatch'

def sampled_rows(rows,n=64):
    rs=[r for r in rows if r['split']=='train']
    return sorted(rs,key=lambda r:(hashlib.sha256(('v2r-audit:'+str(r['id'])).encode()).hexdigest(),str(r['id'])))[:n]

def annotate(fetch,labels):
    def f(row):
        return {j:dict(t,teacher_exact=labels.get(row['id'],{}).get(str(j),'unknown'))
                for j,t in (fetch(row) or {}).items()}
    return f

@torch.no_grad()
def audit_part(m,rows,fetch,rank,world,n=64):
    from teacher_targets import hidden
    dev=m.get_input_embeddings().weight.device
    base=m.get_base_model() if hasattr(m,'peft_config') else m
    mode=m.training
    m.eval()
    labels={}
    try:
        with torch.random.fork_rng(devices=[dev.index] if dev.type=='cuda' else []):
            with torch.autocast('cuda',dtype=torch.float16,enabled=dev.type=='cuda',cache_enabled=False):
                for row in sampled_rows(rows,n)[rank::world]:
                    targets=fetch(row)
                    depths=[j for j,t in targets.items() if t['indices'].numel()]
                    result={}
                    if depths:
                        end=max(row['assistant_spans'][j][1] for j in depths)
                        if end<=base.config.max_position_embeddings:
                            full=hidden(base,row,list(range(end)))
                            for j in depths:
                                lo,hi=row['assistant_spans'][j]
                                pred=[]
                                for a in range(lo,hi-1,32):
                                    b=min(a+32,hi-1)
                                    pred.extend(base.lm_head(full[a-1:b-1]).argmax(-1).tolist())
                                result[str(j)]=exact_status(pred,row['input_ids'][lo:hi])
                            del full
                    labels[row['id']]=result
    finally:
        m.train(mode)
    return labels
