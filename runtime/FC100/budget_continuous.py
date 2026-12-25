"""Frozen single-process continuation. No K/V serialization, task solver, or oracle."""
import gc,hashlib,json,os,time,sys
from pathlib import Path
import torch
from transformers.cache_utils import DynamicCache
from direct_runtime import State,Boundary,advance,compact,generate,validate,sha
from policy import BUDGET,CAP,SUMMARY_CAP,BudgetFailure,trigger,retain,update_anchor,schedule_request,retain_every_revision
from selection import should_compact
ARMS=('BUDGET',)
from actor_contract import select_ids,append_positions,summary_replacement,absorbing,completed
from r3_contract import read as rd,write
import pilot
R=Path(__file__).resolve().parent
PARENT_W='9c80958fdf74e2aa1058f3baf26e4bab622272a8b1af404423c52775befbd2a4'
PARENT_C='cf729dbe90d73cf1bb1f08af8b18f13f27ea5e38289ca7d2e4f87aa191424b24'
SUMMARY_PROMPT=("Compress the actual previous conversation into concise memory for continuing the same meeting planning task. "
    "Preserve the friend, locations, departure time, current travel duration, current opening and closing times, "
    "minimum meeting duration, latest plan, unresolved constraints and any infeasibility. "
    "Distinguish observations from plans. Keep exact relevant numbers and do not invent unknown facts. "
    "Write a concise memory only, not a new solution.")
SUMMARY_PREFIX="Carried self-summary of earlier interaction (memory, not a new observation):\n"
def digest(a):return hashlib.sha256(json.dumps(a,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()
def kvbytes(s):
    return sum(x.keys.numel()*x.keys.element_size()+x.values.numel()*x.values.element_size() for x in s.cache.layers)
def log(folder,tag,**v):
    q=dict(v,tag=tag,pid=os.getpid(),time=time.time());z=json.dumps(q,ensure_ascii=False)
    with (folder/'trace.jsonl').open('a') as f:f.write(z+'\n')
    print(z,flush=True)
def select_cache(s,keep):
    """Select original contextual tensors, keep physical slots contiguous and RoPE coordinates unchanged."""
    validate(s)
    assert keep==sorted(set(keep)) and keep and keep[-1]==s.next_pos-1
    ix={p:i for i,p in enumerate(s.positions)}
    if any(p not in ix for p in keep):raise ValueError('cache position missing')
    c=DynamicCache()
    for j,l in enumerate(s.cache.layers):
        ii=torch.tensor([ix[p] for p in keep],device=l.keys.device,dtype=torch.long)
        c.update(l.keys.index_select(-2,ii),l.values.index_select(-2,ii),j)
    z=State(c,list(keep),s.next_pos);validate(z);return z
def prefill(m,ids,positions):
    s,_=advance(m,State(),ids,positions,last_only=True);return s
def clone(s):return select_cache(s,list(s.positions))
def decode(m,t,s,logits,cap):
    s,g=generate(m,s,logits,t.eos_token_id,t.pad_token_id,cap)
    return s,pilot.generation(t,g)
def user_turn(t,text,generate_reply):
    end='<|im_start|>assistant\n' if generate_reply else ''
    return list(t.encode('<|im_start|>user\n'+text+'<|im_end|>\n'+end,add_special_tokens=False))
def init(m,t,r):
    s,l=advance(m,State(),r['prefix_ids'],last_only=True);sync();ts=time.monotonic()
    s,g=decode(m,t,s,l,CAP);sync();seconds=time.monotonic()-ts
    if not completed(g):return None,None,g,seconds
    s,_=advance(m,s,r['newline'],last_only=True)
    ids=r['prefix_ids']+g['ids']+r['newline']
    assert len(ids)==len(s.positions)==s.next_pos and len(ids)<=BUDGET
    return s,ids,g,seconds
def compact_for_budget(m,t,s,ids,r,arm,anchor,available):
    before=list(s.positions);end=s.next_pos
    info=dict(arm=arm,before_positions=len(before),before_logical_end=end,available=available,
              before_kv_bytes=kvbytes(s),anchor=anchor,before_ids_sha=digest(ids),before_position_sha=digest(before))
    sync();started=time.monotonic()
    if arm=='SUMMARY':
        # The summarizer sees only this arm's current, active K/V. No discarded text or truth.
        prompt=user_turn(t,SUMMARY_PROMPT,True)
        temp=clone(s);temp,l=advance(m,temp,prompt,last_only=True)
        sync();ts=time.monotonic();temp,g=decode(m,t,temp,l,SUMMARY_CAP);sync()
        info.update(summary_output=g,summary_writer_seconds=time.monotonic()-ts,
                    summary_writer_peak_positions=len(temp.positions),summary_writer_prompt_tokens=len(prompt),
                    summary_writer_input_active_positions=len(before))
        del temp
        if not completed(g):
            info.update(reason='summary_generation_incomplete',seconds=time.monotonic()-started)
            raise CompactionFailure('summary_generation_incomplete',info)
        replacement=user_turn(t,SUMMARY_PREFIX+g['text'],False)
        info['summary_replacement_tokens']=len(replacement)
        try:newids,newpos=summary_replacement(ids,before,r['public_end'],end,replacement,available)
        except BudgetFailure as e:
            info.update(reason=str(e),seconds=time.monotonic()-started)
            raise CompactionFailure(str(e),info)
        sync();ts=time.monotonic();new=prefill(m,newids,newpos);sync()
        info['summary_rebuild_seconds']=time.monotonic()-ts
    else:
        try:keep=retain_every_revision(before,r['public_end'],anchor,available) if arm=='PLAN_KV' else retain(arm,before,r['public_end'],anchor,available)
        except BudgetFailure as e:
            info.update(reason=str(e),seconds=time.monotonic()-started)
            raise CompactionFailure(str(e),info)
        newids=select_ids(ids,before,keep)
        if arm=='PLAN_KV':
            # Same Direct Plan-KV selection as the hard-reset implementation, without save/load.
            lo=before[r['public_end']]
            assert lo<=anchor<end and keep==[p for p in before if not lo<=p<anchor]
            new=s if lo==anchor else compact(s,Boundary(lo,anchor,end))
            assert new.positions==keep
        elif arm=='SLIDING':
            new=select_cache(s,keep)
        elif arm=='TEXT_PLAN':
            new=prefill(m,newids,keep)
        else:raise ValueError(arm)
    sync();assert new.next_pos==end and len(new.positions)==len(newids)<=available
    assert new.positions[:r['public_end']]==list(range(r['public_end']))
    assert newids[:r['public_end']]==r['prefix_ids'][:r['public_end']]
    info.update(after_positions=len(new.positions),after_logical_end=new.next_pos,
                after_kv_bytes=kvbytes(new),removed_positions=len(before)-len(new.positions),
                retained_positions=list(new.positions),after_position_sha=digest(new.positions),
                after_ids_sha=digest(newids),seconds=time.monotonic()-started)
    assert info['removed_positions']>=0
    info['hold_noop']=info['removed_positions']==0
    if info['hold_noop']:assert arm=='PLAN_KV' and new is s and before==new.positions
    return new,newids,info
class CompactionFailure(BudgetFailure):
    def __init__(self,reason,record):
        super().__init__(reason);self.record=record
def rollout(m,t,r,base,baseids,prior,schedule,folder,context,initial_anchor):
    assert schedule in ARMS
    arm='PLAN_KV'
    s=clone(base) if base is not None else None
    ids=list(baseids) if baseids is not None else None
    anchor=initial_anchor;reason=None if s is not None else 'shared_initialization_incomplete'
    if s is not None:assert anchor in s.positions and anchor>=r['public_end']
    out=[];ncompact=0
    for event in r['steps']:
        d=event['depth']
        if reason is not None:
            q=absorbing(d,reason)
        else:
            suffix=event['suffix'];tail=r['newline'];pre=len(s.positions);end=s.next_pos
            need=len(suffix)+CAP+len(tail)
            do=should_compact(schedule,pre,len(suffix),CAP,len(tail),BUDGET)
            q=dict(depth=d,status='OK',reason=None,output=None,field=event['field'],delta=event['delta'],
                active_before=pre,logical_before=end,active_ids_sha=digest(ids),active_position_sha=digest(s.positions),
                reserve=need,compaction_triggered=do,budget_would_trigger=trigger(pre,len(suffix),CAP,len(tail),BUDGET),compaction=None,completed_compactions_before=ncompact,
                anchor_before=anchor)
            if do:
                try:
                    s,ids,info=compact_for_budget(m,t,s,ids,r,arm,anchor,BUDGET-need)
                    q['compaction']=info;ncompact+=int(info['removed_positions']>0)
                except CompactionFailure as e:
                    q.update(status='BUDGET_OR_SUMMARY_FAILURE',reason=str(e),compaction=e.record)
                    reason=str(e)
            if reason is None:
                q.update(active_before_read=len(s.positions),read_logical_start=s.next_pos,
                         read_input_sha=digest(ids),read_positions_sha=digest(s.positions))
                if arm!='FULL':assert len(s.positions)+need<=BUDGET
                start=s.next_pos+len(suffix)-len(r['assistant_header'])
                assert suffix[-len(r['assistant_header']):]==r['assistant_header']
                pos0=list(s.positions);end0=s.next_pos
                sync();ts=time.monotonic();s,l=advance(m,s,suffix,last_only=True);sync()
                q['prefill_seconds']=time.monotonic()-ts
                sync();ts=time.monotonic();s,g=decode(m,t,s,l,CAP);sync()
                q['generation_seconds']=time.monotonic()-ts;q['output']=g
                ids+=suffix+g['ids']
                pp,nxt=append_positions(pos0,end0,len(suffix)+len(g['ids']))
                assert s.positions==pp and s.next_pos==nxt and len(ids)==len(pp)
                if not completed(g):
                    q.update(status='GENERATION_INCOMPLETE',reason=g['stop_reason'])
                    reason='generation_incomplete'
                else:
                    s,_=advance(m,s,tail,last_only=True);ids+=tail
                    pp,nxt=append_positions(pp,nxt,len(tail));assert s.positions==pp and s.next_pos==nxt
                    anchor=update_anchor(anchor,start,g['text'])
                assert len(ids)==len(s.positions)
                if arm!='FULL':assert len(s.positions)<=BUDGET
                q.update(active_after=len(s.positions),logical_after=s.next_pos,anchor_after=anchor,
                         after_ids_sha=digest(ids),after_position_sha=digest(s.positions),
                         after_kv_bytes=kvbytes(s),completed_compactions_after=ncompact,
                         generation_input_tokens=len(suffix),generated_tokens=len(g['ids']))
            else:q['completed_compactions_after']=ncompact
        out.append(q);log(folder,'revision',case=r['case'],arm=schedule,**context,**q)
    assert len(out)==10
    del s;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return out
