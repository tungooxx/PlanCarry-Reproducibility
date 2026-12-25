"""Full then masked single-boundary Plan-KV training on synchronized independent GPUs."""
import os
# The tested G0 model loader places its quantized weights on visible GPU 0.
local_rank=int(os.environ.get('LOCAL_RANK','0'))
visible=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
assert local_rank<len(visible)
os.environ['CUDA_VISIBLE_DEVICES']=visible[local_rank]
import gc,hashlib,json,math,random,subprocess,time
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
import pilot
from direct_runtime import boundary_from_row,attention_mask,training_batch,sha
from schedule_stage1 import make_batches,assign,expected_steps
R=Path(__file__).resolve().parent
OUT=R/'outputs'
SEED=61208
EPOCHS=6
def read(name):
    a=[json.loads(l) for l in (R/name).read_text().splitlines()]
    for r in a:
        b=boundary_from_row(r);n=len(r['input_ids'])
        assert n<=4096 and r['spans']['target_body']==[r['spans']['new_input'][1],n]
        keep=set()
        for key in ('prior_body','target_body'):
            lo,hi=r['spans'][key];keep.update(range(lo,hi))
        assert all(v==(r['input_ids'][j] if j in keep else -100) for j,v in enumerate(r['labels']))
    return a
def log(tag,**kw):
    record=dict(tag=tag,rank=rank,time=time.time(),**kw)
    s=json.dumps(record,ensure_ascii=False)
    with (OUT/f'trace_rank{rank}.jsonl').open('a') as f:f.write(s+'\n')
    print(s,flush=True)
def atomic_json(path,v):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2))
    os.replace(tmp,path)
def loss_for(m,r,phase):
    ids=torch.tensor([r['input_ids']],device='cuda',dtype=torch.long)
    n=ids.shape[1]; lab=torch.tensor(r['labels'][1:],device='cuda',dtype=torch.long)
    select=torch.nonzero(lab!=-100,as_tuple=False).flatten()
    assert select.numel()>0
    # Sparse vocabulary projection only at supervised next-token positions.
    mask=attention_mask(n,boundary_from_row(r),torch.float16,'cuda') if phase>=2 else None
    z=m(input_ids=ids,position_ids=torch.arange(n,device='cuda')[None,:],
          attention_mask=mask,use_cache=False,logits_to_keep=select).logits
    assert z.shape[1]==select.numel()
    return F.cross_entropy(z[0].float(),lab.index_select(0,select))
def allreduce_grads(params):
    f=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
    dist.all_reduce(f,op=dist.ReduceOp.SUM)
    offset=0
    for p in params:
        p.grad=f[offset:offset+p.numel()].view_as(p).clone();offset+=p.numel()
def validate(m,rows,phase):
    m.eval();losses=[]
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for i in range(rank,len(rows),world):
            r=rows[i];loss=float(loss_for(m,r,phase))
            assert math.isfinite(loss)
            losses.append(dict(id=r['id'],family=r['family'],loss=loss))
    allrows=[None]*world;dist.all_gather_object(allrows,losses)
    m.train()
    return [r for a in allrows for r in a]
def save(m,opt,scaler,phase,step,metrics):
    rng=dict(rank=rank,python=random.getstate(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state())
    allrng=[None]*world;dist.all_gather_object(allrng,rng)
    if rank==0:
        p=OUT/f'epoch{phase}';p.mkdir(exist_ok=False)
        m.save_pretrained(p,safe_serialization=True)
        torch.save(dict(optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=allrng,epoch=phase,step=step),p/'resume_state.pt')
        meta=dict(epoch=phase,attention='full' if phase==1 else 'masked',step=step,weights_sha=sha(p/'adapter_model.safetensors'),config_sha=sha(p/'adapter_config.json'),resume_sha=sha(p/'resume_state.pt'),**metrics)
        atomic_json(p/'CHECKPOINT.json',meta);log('checkpoint_saved',**meta)
    dist.barrier()
def train():
    global rank,world
    torch.cuda.set_device(0);dist.init_process_group('nccl')
    rank=dist.get_rank();world=dist.get_world_size()
    assert world==2
    OUT.mkdir(exist_ok=True)
    train_rows=read('TRAIN_ENCODED.jsonl');val_rows=read('VAL_ENCODED.jsonl')
    report=json.loads((R/'DATA_REPORT.json').read_text())
    assert len(train_rows)==report['splits']['TRAIN']['rows'] and len(val_rows)==report['splits']['VAL']['rows']
    assert not ({r['case'] for r in train_rows}&{r['case'] for r in val_rows})
    pilot.OUT=OUT
    m,t,mid=pilot.model_load(training=True)
    params=[p for p in m.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==20185088
    for p in params:dist.broadcast(p.data,src=0)
    opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    # Verify sparse loss and both phases on the actual quantized model.
    small=min(train_rows,key=lambda r:len(r['input_ids']))
    longest=max(train_rows,key=lambda r:len(r['input_ids']))
    with torch.random.fork_rng(devices=[0]):
        m.eval()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for phase in (1,2):
                a=float(m(**training_batch(small,phase,'cuda')).loss)
                b=float(loss_for(m,small,phase))
                assert abs(a-b)<.03,(a,b,phase)
                log('sparse_loss_equivalence',phase=phase,reference=a,optimized=b)
        m.train()
        for phase in (1,2):
            m.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):loss=loss_for(m,longest,phase)
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(params,1.)
            assert torch.isfinite(gn) and float(gn)>0
            log('gradient_gate',phase=phase,tokens=len(longest['input_ids']),loss=float(loss.detach()),grad_norm=float(gn),peak_reserved=torch.cuda.max_memory_reserved())
    m.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache();dist.barrier()
    torch.manual_seed(SEED+rank);random.seed(SEED+rank)
    if rank==0:
        atomic_json(OUT/'TRAIN_GATE.json',dict(passed=True,world=world,optimizer_updates=0,max_tokens=len(longest['input_ids'])))
        log('train_start',epochs=EPOCHS,train_rows=len(train_rows),validation_rows=len(val_rows),total_steps=EPOCHS*expected_steps(len(train_rows)),lr=1e-4,world=world,model=mid)
    step=0;history=[]
    for phase in range(1,EPOCHS+1):
        batches=make_batches(train_rows,SEED+phase);epoch_loss=0.;seen=0
        for batch in batches:
            tic=time.monotonic();mine=assign(train_rows,batch,world)[rank]
            retry=0
            while True:
                opt.zero_grad(set_to_none=True);local_sum=0.;local_tokens=0
                for i in mine:
                    r=train_rows[i]
                    with torch.autocast('cuda',dtype=torch.float16):loss=loss_for(m,r,phase)
                    assert torch.isfinite(loss),(r['id'],phase)
                    local_sum+=float(loss.detach());local_tokens+=len(r['input_ids'])
                    scaler.scale(loss/len(batch)).backward()
                # For a final batch with no local rows, initialize scaler on this rank.
                if not mine:scaler.scale(torch.zeros((),device='cuda'))
                allreduce_grads(params);scaler.unscale_(opt)
                gn=torch.nn.utils.clip_grad_norm_(params,1.)
                before=scaler.get_scale()
                scaler.step(opt);scaler.update()
                if scaler.get_scale()>=before:
                    assert math.isfinite(float(gn)) and float(gn)>0
                    break
                retry+=1;log('overflow_retry',phase=phase,step=step+1,old_scale=before,new_scale=scaler.get_scale(),retry=retry)
                if scaler.get_scale()<1.:raise RuntimeError('Nonfinite gradients at minimum loss scale')
            z=torch.tensor([local_sum,local_tokens,len(mine)],device='cuda',dtype=torch.float64)
            dist.all_reduce(z);step+=1;seen+=int(z[2]);epoch_loss+=float(z[0])
            dt=time.monotonic()-tic
            log('optimizer_step',phase=phase,step=step,total_steps=EPOCHS*expected_steps(len(train_rows)),loss=float(z[0])/len(batch),grad_norm=float(gn),lr=opt.param_groups[0]['lr'],samples=len(batch),local_samples=len(mine),input_tokens=int(z[1]),seconds=dt,tokens_per_second=float(z[1])/dt,amp_scale=scaler.get_scale(),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),ids=[train_rows[i]['id'] for i in mine])
            if rank==0 and step%10==0:
                q=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
                log('gpu_telemetry',values=q.stdout.strip().splitlines())
        assert seen==len(train_rows)
        v=validate(m,val_rows,phase);assert len(v)==len(val_rows) and len(set(x['id'] for x in v))==len(v)
        metrics=dict(train_loss=epoch_loss/seen,val_loss=sum(x['loss'] for x in v)/len(v),rows=seen,val_rows=len(v))
        if rank==0:atomic_json(OUT/f'VAL_EPOCH{phase}.json',v)
        save(m,opt,scaler,phase,step,metrics);history.append(metrics)
        log('epoch_complete',phase=phase,step=step,**metrics)
    if rank==0:
        atomic_json(OUT/'TRAIN_DONE.json',dict(epochs=EPOCHS,steps=step,train_rows=len(train_rows),world=world,history=history))
        assert step==EPOCHS*expected_steps(len(train_rows))
        print('STAGE1_COMPLETE',flush=True)
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':train()
