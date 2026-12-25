"""Actual disk-serialized K/V forward and segmentwise reverse-mode replay.

No graph is serialized: the gradient of each restored tensor is explicitly
propagated to the replayed writer segment. Parameters remain fixed per row.
"""
import contextlib, tempfile, os, json, resource
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache
from direct_runtime import State,Boundary,compact,save_bank,load_bank,validate
from segments import split_row
from balanced import segment_term,group
import math
from joint import take_live
from state_contract import branch_row

def device_of(m):
    return m.get_input_embeddings().weight.device

def rng_capture(dev):
    return (torch.random.get_rng_state(),torch.cuda.get_rng_state(dev) if dev.type=='cuda' else None)

@contextlib.contextmanager
def replay_rng(dev,snapshot):
    with torch.random.fork_rng(devices=[dev.index] if dev.type=='cuda' else []):
        torch.random.set_rng_state(snapshot[0])
        if dev.type=='cuda':torch.cuda.set_rng_state(snapshot[1],dev)
        yield

def restore(m,path,identity,digest,leaf=False):
    # Existing inference-runtime checker requires eval mode; toggling does not
    # compute any activations or consume RNG. Restore original mode immediately.
    mode=m.training;m.eval()
    try:s=load_bank(m,path,identity,digest)
    finally:m.train(mode)
    leaves=[]
    if leaf:
        for l in s.cache.layers:
            for v in (l.keys,l.values):
                assert v.is_leaf and v.grad_fn is None
                v.requires_grad_(True);leaves.append(v)
    return s,leaves

def forward_segment(m,s,r,seg,want_loss,return_logits=False):
    validate(s);lo,hi=seg['start'],seg['end']; assert s.next_pos==lo
    dev=device_of(m);n=len(s.positions);q=hi-lo
    pos=r['position_ids'][lo:hi]
    assert pos==list(range(lo,hi)) and q>1
    inp=torch.tensor([r['input_ids'][lo:hi]],dtype=torch.long,device=dev)
    phy=torch.arange(n,n+q,device=dev)
    allowed=torch.arange(n+q,device=dev)[None,:]<=phy[:,None]
    dtype=m.get_input_embeddings().weight.dtype
    if not dtype.is_floating_point:dtype=torch.float16
    mask=torch.zeros((1,1,q,n+q),device=dev,dtype=dtype).masked_fill(~allowed[None,None],torch.finfo(dtype).min)
    target=[(i-1,r['labels'][lo+i]) for i in range(1,q) if r['labels'][lo+i]!=-100]
    assert len(target)==seg['targets']
    keep=torch.tensor([i for i,_ in target],device=dev,dtype=torch.long) if want_loss else 1
    ctx=torch.autocast('cuda',dtype=torch.float16,cache_enabled=False) if dev.type=='cuda' else contextlib.nullcontext()
    from reader import route
    with ctx, route(n < lo):
        z=m(input_ids=inp,position_ids=torch.tensor([pos],device=dev),cache_position=phy,
            attention_mask=mask,past_key_values=s.cache if s.cache is not None else DynamicCache(),
            use_cache=True,logits_to_keep=keep,return_dict=True)
        loss=None
        if want_loss:
            y=torch.tensor([v for _,v in target],device=dev,dtype=torch.long)
            assert z.logits.shape[:2]==(1,len(target))
            loss=F.cross_entropy(z.logits[0].float(),y,reduction='sum')
    s=State(z.past_key_values,s.positions+pos,hi);validate(s)
    if seg['drop'] is not None:
        s=compact(s,Boundary(*seg['drop'],hi))
        assert s.positions==list(range(r['boundaries'][0][0]))+list(range(seg['drop'][1],hi))
    if seg["hold"]:
        assert s.positions==list(range(r["boundaries"][0][0]))+list(range(seg["retained_start"],hi))
    return (s,loss,z.logits[0]) if return_logits else (s,loss)

def state_loss(m,s,probe):
    # A separate cache object, sharing the original differentiable tensors.
    # DynamicCache.update appends out-of-place; main context is not advanced.
    c=DynamicCache()
    for i,l in enumerate(s.cache.layers):c.update(l.keys,l.values,i)
    r,seg=branch_row(s.next_pos,probe)
    assert len(s.positions)+seg['end']-seg['start']<=4096
    _,loss=forward_segment(m,State(c,list(s.positions),s.next_pos),r,seg,True)
    return loss,seg['targets']

def flat_bank(s):return [v for l in s.cache.layers for v in (l.keys,l.values)]
def gate_memory(identity,dev,j,phase,seg):
    if not identity.startswith('S2:quantized_gate:') or dev.type!='cuda':return
    report=dict(tag='checkpoint_gate_memory',identity=identity,rank=os.environ.get('LOCAL_RANK'),segment=j,phase=phase,start=seg['start'],end=seg['end'],allocated=torch.cuda.memory_allocated(dev),peak_allocated=torch.cuda.max_memory_allocated(dev),reserved=torch.cuda.memory_reserved(dev),host_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for n in ('memory.current','memory.max','memory.events'):
        try:report[n]=Path('/sys/fs/cgroup',n).read_text().strip()
        except OSError:pass
    print(json.dumps(report),flush=True)


def train_row(m,r,folder,identity,scale_loss=lambda x:x,verify_replay=False,segment_weights=None,handoffs=None,state_weight=0.,kd=None):
    """Accumulate exact row loss gradients; caller alone owns optimizer steps."""
    segs=split_row(r);dev=device_of(m);total=sum(s['targets'] for s in segs)
    if segment_weights is None:weights=[x['targets']/total for x in segs]
    else:
        weights=list(segment_weights)
        assert len(weights)==len(segs) and all(math.isfinite(w) and w>0 for w in weights)
    modes=list(handoffs) if handoffs is not None else ["DISK"]*(len(segs)-1)
    assert len(modes)==len(segs)-1 and all(x in ("LIVE","DISK") for x in modes)
    live=None;live_checks=0
    probes=r.get('state_probes',{})
    assert math.isfinite(state_weight) and state_weight>=0
    assert all(k==str(int(k)) and 1<=int(k)<len(segs)-1 for k in probes)
    state_stats=[];state_sum=0.;state_targets=0;state_objective=0.
    objective_sum=0.
    saved=[];rng=[];loss_sum=0.;grad_l1=[];bytes_total=0;hashes=[];replay_error=0.;segment_stats=[];commit_stats=[]
    assert not getattr(m,'is_gradient_checkpointing',False)
    with tempfile.TemporaryDirectory(prefix='kvrow-',dir=folder) as tmp:
        tmp=Path(tmp)
        # Forward producer: actual prefix banks, with no autograd graph retained.
        for j,seg in enumerate(segs[:-1]):
            if j==0:s=State()
            else:
                carry_live=take_live(modes[j-1],live)
                s=carry_live if carry_live is not None else restore(m,*saved[j-1])[0]
                live=None;del carry_live
            rng.append(rng_capture(dev))
            with torch.no_grad():s,_=forward_segment(m,s,r,seg,False)
            path=tmp/f'boundary_{j}.pt';key=f'{identity}:boundary{j}'
            digest=save_bank(s,path,key)
            saved.append((path,key,digest));hashes.append(digest);bytes_total+=path.stat().st_size
            if modes[j]=="LIVE":
                live=s
                if verify_replay:
                    exact=restore(m,*saved[j])[0]
                    assert live.positions==exact.positions and live.next_pos==exact.next_pos
                    assert len(flat_bank(live))==len(flat_bank(exact))
                    assert all(a.dtype==b.dtype and torch.equal(a,b) for a,b in zip(flat_bank(live),flat_bank(exact)))
                    live_checks+=1;del exact
            else:live=None
            commit_stats.append(dict(depth=j,hold=seg["hold"],positions=len(s.positions),logical_end=s.next_pos,bytes=path.stat().st_size,sha=digest,handoff=modes[j]))
            del s
        # Reverse replay. The last segment consumes the persisted bank and
        # generates downstream adjoints. Earlier segments consume their own
        # restored input, then VJP through retained output tensors.
        carry=None
        for j in reversed(range(len(segs))):
            # On a detached restored copy, compute the auxiliary adjoint of
            # the exact committed bank. Scale once; add to the already-scaled
            # continuation adjoint BEFORE replaying the original writer.
            if state_weight>0 and str(j) in probes:
                assert carry is not None and j<len(saved)
                with replay_rng(dev,rng[j]):
                    aux,aleaves=restore(m,*saved[j],leaf=True)
                    al,an=state_loss(m,aux,probes[str(j)])
                    assert torch.isfinite(al)
                    at=state_weight*al/an
                    scale_loss(at).backward()
                    ag=[v.grad.detach() if v.grad is not None else torch.zeros_like(v) for v in aleaves]
                    assert len(ag)==len(carry) and all(x.shape==y.shape and torch.isfinite(x).all() for x,y in zip(ag,carry))
                    mag=sum(float(x.float().abs().sum()) for x in ag)
                    assert mag>0,'NO_STATE_BANK_ADJOINT'
                    carry=[x+y for x,y in zip(carry,ag)]
                    state_sum+=float(al.detach());state_targets+=an
                    state_objective+=float(at.detach());objective_sum+=float(at.detach())
                    state_stats.append(dict(depth=j,tokens=an,sum_ce=float(al.detach()),mean_ce=float(al.detach())/an,weighted_ce=float(at.detach()),bank_grad_l1=mag))
                    del aux,aleaves,al,at,ag
            if j==len(segs)-1 and modes[j-1]=="LIVE":
                s=take_live("LIVE",live);live=None
                leaves=flat_bank(s)
                for v in leaves:
                    assert v.is_leaf and v.grad_fn is None
                    v.requires_grad_(True)
            else:
                assert live is None
                s,leaves=(State(),[]) if j==0 else restore(m,*saved[j-1],leaf=True)
            ctx=contextlib.nullcontext() if j==len(segs)-1 else replay_rng(dev,rng[j])
            with ctx:
                gate_memory(identity,dev,j,'before_forward',segs[j])
                target = kd.get(j) if kd else None
                extra = None
                kd_norm = 0.
                kd_diag = {}
                weighted_mem = 0.
                if target and target['indices'].numel():
                    from memory_loss import grouped_kl, plan_adjoint
                    positions = list(s.positions)
                    assert j and leaves and positions == target['positions']
                    s,loss,logits = forward_segment(m,s,r,segs[j],True,return_logits=True)
                    mem = .2 * weights[j] * grouped_kl(logits,target)
                    if hasattr(m, "pc_reader"):
                        from reader import add_reader_grad
                        if len(positions) >= segs[j]['start']:
                            raise ValueError("KD without prior deletion")
                        status=target.get('teacher_exact','unknown')
                        kd_diag.update(teacher_exact=status, response_tokens=segs[j]['targets'],
                            selected_ce=float(F.cross_entropy(logits.index_select(0,target['indices'].to(logits.device)).float(),
                                torch.tensor(r['labels'][r['assistant_spans'][j][0]:r['assistant_spans'][j][1]],device=logits.device).index_select(0,target['indices'].to(logits.device))).detach()))
                        if status!='unknown':
                            kd_norm = add_reader_grad(m, scale_loss(mem),
                                ce_loss=scale_loss(segment_term(loss,segs[j]['targets'],weights[j])),diagnostics=kd_diag)
                        else:
                            kd_norm = add_reader_grad(m, scale_loss(mem))
                    else:  # V1 reference path for unmodified fixtures
                        extra = plan_adjoint(scale_loss(mem),leaves,positions,target['body'])
                    weighted_mem = float(mem.detach())
                    objective_sum += weighted_mem
                    del mem, logits
                else:
                    s,loss=forward_segment(m,s,r,segs[j],True)
                gate_memory(identity,dev,j,'after_forward',segs[j])
                assert torch.isfinite(loss)
                loss_sum+=float(loss.detach())
                segment_stats.append(dict(depth=j,kind=segs[j]["kind"],target_status=r.get("target_statuses",["UNKNOWN"]*len(segs))[j],sum_ce=float(loss.detach()),tokens=segs[j]["targets"],mean_ce=float(loss.detach())/segs[j]["targets"],hold=segs[j]["hold"]))
                term=segment_term(loss,segs[j]['targets'],weights[j])
                objective_sum+=float(term.detach())
                segment_stats[-1].update(group=group(j),coefficient=weights[j],weighted_ce=float(term.detach()))
                if kd is not None:
                    segment_stats[-1].update(kd_tokens=len(target['w']) if target else 0,
                        kd_mass=float(target['w'].sum()) if target else 0.,
                        kd_objective=weighted_mem,reader_kd_scaled_norm=kd_norm,**kd_diag)
                scaled=scale_loss(term)
                if carry is None:
                    scaled.backward()
                else:
                    out=flat_bank(s)
                    assert len(out)==len(carry)
                    if verify_replay:
                        original=restore(m,*saved[j])[0]
                        assert original.positions==s.positions and original.next_pos==s.next_pos
                        for a,b in zip(out,flat_bank(original)):
                            assert torch.allclose(a.detach(),b,rtol=1e-3,atol=2e-3),'RNG_REPLAY_MISMATCH'
                            replay_error=max(replay_error,float((a.detach().float()-b.float()).abs().max()))
                        del original
                    assert all(a.shape==g.shape and a.requires_grad for a,g in zip(out,carry))
                    torch.autograd.backward([scaled,*out],[None,*carry])
                    del out
                gate_memory(identity,dev,j,'after_backward',segs[j])
                if j:
                    carry=[v.grad.detach() if v.grad is not None else torch.zeros_like(v) for v in leaves]
                    if extra is not None:
                        carry = [g+e for g,e in zip(carry,extra)]
                        del extra
                    assert all(torch.isfinite(g).all() for g in carry),'NONFINITE_BANK_ADJOINT'
                    mag=sum(float(g.float().abs().sum()) for g in carry)
                    assert mag>0,'NO_RESTORED_KV_GRADIENT'
                    grad_l1.append(mag)
                else:carry=None
            del s,leaves,loss,scaled
        assert len(saved)==len(grad_l1)==len(segs)-1
    return dict(loss=loss_sum/total,objective_loss=objective_sum,objective_mass=sum(weights),supervised_tokens=total,banks=len(saved),serialized_bytes=bytes_total,bank_hashes=hashes,bank_adjoint_l1=grad_l1,replay_max_abs=replay_error,segments=sorted(segment_stats,key=lambda x:x["depth"]),commits=commit_stats,handoffs=modes,live_checks=live_checks,state_probe_count=len(state_stats),state_targets=state_targets,state_loss=state_sum/state_targets if state_targets else None,state_objective=state_objective,state_mass=state_weight*len(state_stats),state_stats=sorted(state_stats,key=lambda x:x["depth"]))
