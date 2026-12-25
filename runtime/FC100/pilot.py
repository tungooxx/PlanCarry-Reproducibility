"""G0 direct plan-KV pilot. All model loading/training restricted to Kaggle T4."""
import gc, hashlib, json, math, os, random, sys, time, traceback
from pathlib import Path
import torch
from direct_runtime import (State, Boundary, advance, compact, attention_mask,
    archived_commit, boundary_from_row, generate, reader_suffix, training_batch,
    save_bank, load_bank, sha)
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
REPO='Qwen/Qwen2.5-7B-Instruct'
REV='a09a35458c702b33eeacc393d103063234e8bc28'
BASE=REPO+'@'+REV+':nf4-double-fp16:sdpa'
SEED=61205
READ_CAP=256
PRIOR_CAP=256
ARMS=('full','compact','reprefill')

def model_identity(weights_sha,config_sha):
    return BASE+':'+weights_sha+':'+config_sha

def schedule(n):
    x=list(range(n));random.Random(SEED).shuffle(x)
    return [x[i:i+8] for i in range(0,n,8)]

def read(name):return json.loads((OUT/name).read_text())
def write(name,obj):
    OUT.mkdir(exist_ok=True)
    p=OUT/name;q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(obj,ensure_ascii=False,indent=2));os.replace(q,p)
def log(tag,**kw):
    OUT.mkdir(exist_ok=True)
    x={**kw,"tag":tag,"pid":os.getpid(),"time":time.time()}
    s=json.dumps(x,ensure_ascii=False)
    with (OUT/'trace.jsonl').open('a') as f:f.write(s+'\n')
    print(s,flush=True)
def cleanup():
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
def rows(split):
    p=ROOT/(split+'_ENCODED.jsonl')
    a=[json.loads(s) for s in p.read_text().splitlines()]
    assert len(a)==(146 if split=='TRAIN' else 41)
    assert len({r['case'] for r in a})==(46 if split=='TRAIN' else 10)
    for r in a:
        boundary_from_row(r)
        assert ('labels' in r)==(split=='TRAIN')
        assert ('target_body' in r['spans'])==(split=='TRAIN')
    return a
def generation(t,g):
    return dict(ids=g.ids,text=t.decode(g.ids,skip_special_tokens=True),
                raw=t.decode(g.ids,skip_special_tokens=False),
                terminated=g.terminated,stop_reason=g.stop_reason,error=None)
def reader(m,t,s,suffix,cap):
    s,l=advance(m,s,suffix,last_only=True)
    s,g=generate(m,s,l,t.eos_token_id,t.pad_token_id,cap)
    return generation(t,g)
@torch.no_grad()
def online_prior(m,t,r,cap):
    # Never pass archived assistant completion into this writer.
    b=boundary_from_row(r);prefix=r['input_ids'][:r['spans']['prior_body'][0]]
    s,l=advance(m,State(),prefix,last_only=True)
    s,g=generate(m,s,l,t.eos_token_id,t.pad_token_id,cap)
    raw=generation(t,g)
    if not g.terminated or not raw['text'].strip():return None,None,None,raw
    tail=t.encode('\n',add_special_tokens=False)
    s,_=advance(m,s,tail,last_only=True)
    ids=prefix+g.ids+tail
    assert s.next_pos==len(ids)
    return s,Boundary(b.start,b.end,len(ids)),ids,raw

@torch.no_grad()
def evaluate_row(m,t,r,view,bank_path=None,mid=None,cap=READ_CAP,prior_cap=PRIOR_CAP):
    assert view in ('archived','online')
    result=dict(id=r['id'],case=r['case'],event=r['event'],revision_required=r['revision_required'],view=view,
                status='OK',arms={a:None for a in ARMS})
    if view=='archived':
        full,b=archived_commit(m,r)
        ids=r['input_ids'][:b.commit_end]
        p=ids[r['spans']['prior_body'][0]:]
        result['prior']=dict(ids=p,text=t.decode(p,skip_special_tokens=True),raw=t.decode(p,skip_special_tokens=False),source='ARCHIVED_TEACHER_FORCED')
    else:
        full,b,ids,prior=online_prior(m,t,r,prior_cap)
        result['prior']=dict(prior,source='ONLINE_UNFORCED')
        if full is None:
            result['status']='PRIOR_GENERATION_FAILED'
            return result,None
    c=compact(full,b);positions=list(c.positions);suffix=reader_suffix(r)
    result.update(kept=len(positions),removed=b.end-b.start,logical_end=c.next_pos)
    ix=None
    if bank_path is not None:
        h=save_bank(c,bank_path,mid)
        ix=dict(id=r['id'],case=r['case'],view=view,file=Path(bank_path).name,sha=h,
                suffix=suffix,writer_pid=os.getpid(),model=mid)
    result['arms']['compact']=reader(m,t,c,suffix,cap)
    if ix is not None:ix['expected']=result['arms']['compact']
    del c
    result['arms']['full']=reader(m,t,full,suffix,cap)
    del full
    re,_=advance(m,State(),[ids[i] for i in positions],positions,last_only=True)
    assert re.next_pos==len(ids)
    result['arms']['reprefill']=reader(m,t,re,suffix,cap)
    return result,ix

def reset_row(m,t,ix,folder,mid,cap=READ_CAP):
    if ix['model']!=mid:raise ValueError('index identity mismatch')
    s=load_bank(m,Path(folder)/ix['file'],mid,ix['sha'])
    answer=reader(m,t,s,ix['suffix'],cap)
    return dict(id=ix['id'],case=ix['case'],view=ix['view'],pid=os.getpid(),
                writer_pid=ix['writer_pid'],answer=answer,
                same_ids=answer['ids']==ix['expected']['ids'],
                same_termination=answer['stop_reason']==ix['expected']['stop_reason'])

def adapter_meta(stage):
    a=read('STAGE'+str(stage)+'.json')
    p=OUT/('stage'+str(stage))
    assert sha(p/'adapter_model.safetensors')==a['weights_sha']
    assert sha(p/'adapter_config.json')==a['config_sha']
    assert model_identity(a['weights_sha'],a['config_sha'])==a['model']
    return p,a['model']

def model_load(training=False,stage=None):
    assert Path('/kaggle/working').is_dir() and torch.cuda.is_available(),'KAGGLE_ONLY'
    assert 'T4' in torch.cuda.get_device_name(0),torch.cuda.get_device_name(0)
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig
    import transformers,peft,bitsandbytes
    from peft import prepare_model_for_kbit_training,LoraConfig,get_peft_model,PeftModel
    torch.manual_seed(SEED)
    t=AutoTokenizer.from_pretrained(REPO,revision=REV,trust_remote_code=False)
    assert t.eos_token_id==151645 and t.pad_token_id is not None and t.pad_token_id!=t.eos_token_id
    m=AutoModelForCausalLM.from_pretrained(REPO,revision=REV,trust_remote_code=False,
        torch_dtype=torch.float16,device_map={'':0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
          bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16),attn_implementation='sdpa')
    assert m.config.hidden_size==3584 and m.config.num_hidden_layers==28
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=training,
                                     gradient_checkpointing_kwargs={'use_reentrant':False})
    mid=model_identity('frozen','none')
    if training:
        assert stage is None
        m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
          target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
          task_type='CAUSAL_LM',bias='none'))
        m.train()
        count=sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert count==20185088,count
        log('trainable',n=count)
    else:
        if stage is not None:
            p,mid=adapter_meta(stage)
            m=PeftModel.from_pretrained(m,str(p),is_trainable=False)
        m.eval()
    m.config.use_cache=not training
    log('loaded',model=mid,training=training,stage=stage,gpu=torch.cuda.get_device_name(0),
        torch=torch.__version__,transformers=transformers.__version__,peft=peft.__version__,bitsandbytes=bitsandbytes.__version__)
    return m,t,mid

@torch.inference_mode()
def smoke_writer(m,t,mid):
    ix=[];dev=m.get_input_embeddings().weight.device
    fixtures=[rows('TRAIN')[0],next(r for r in rows('DEV') if r['revision_required'])]
    for i,r in enumerate(fixtures):
        full,b=archived_commit(m,r);c=compact(full,b)
        ids=r['input_ids'][:b.commit_end]+reader_suffix(r);n=len(ids)
        retained=list(c.positions)
        for a,z in zip(c.cache.layers,full.cache.layers):
            assert torch.equal(a.keys,z.keys[:,:,retained,:])
            assert torch.equal(a.values,z.values[:,:,retained,:])
        del full
        ref=m(input_ids=torch.tensor([ids],device=dev),
              position_ids=torch.arange(n,device=dev)[None,:],
              attention_mask=attention_mask(n,b,torch.float32,dev),
              use_cache=False,logits_to_keep=1).logits.float()
        p=OUT/('smoke_'+str(i)+'.pt');h=save_bank(c,p,mid)
        c,l=advance(m,c,reader_suffix(r),last_only=True)
        a=float(torch.nn.functional.cosine_similarity(ref.flatten(),l.float().flatten(),dim=0))
        d=float((ref-l.float()).abs().max())
        log('mask_compact_equivalence',id=r['id'],cosine=a,max_abs=d,kept=len(retained),removed=b.end-b.start)
        assert math.isfinite(a+d) and a>=.999 and d<=.5
        c,g=generate(m,c,l,t.eos_token_id,t.pad_token_id,32)
        ans=generation(t,g)
        ix.append(dict(id=r['id'],case=r['case'],view='smoke',file=p.name,sha=h,model=mid,
                       suffix=reader_suffix(r),expected=ans,writer_pid=os.getpid()))
        del c,l,ref;cleanup()
    write('SMOKE_INDEX.json',ix)
    log('smoke_writer_complete',rows=len(ix))

def smoke_receiver(m,t,mid):
    a=[]
    for x in read('SMOKE_INDEX.json'):
        assert x['writer_pid']!=os.getpid()
        z=reset_row(m,t,x,OUT,mid,32);a.append(z);log('smoke_reset',**z)
        assert z['same_ids'] and z['same_termination']
    assert len(a)==2
    write('SMOKE_RESET.json',a)
    write('SMOKE_GATE.json',dict(passed=True,fixtures=2,pid=os.getpid()))

def grad_check(m,row):
    dev=m.get_input_embeddings().weight.device
    params=[p for p in m.parameters() if p.requires_grad]
    # No optimizer update; restore dropout RNG after diagnostic.
    with torch.random.fork_rng(devices=[0]):
        for stage in (1,2):
            m.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                loss=m(**training_batch(row,stage,dev)).loss
            assert torch.isfinite(loss)
            loss.backward()
            n=torch.nn.utils.clip_grad_norm_(params,1.)
            assert torch.isfinite(n) and float(n)>0
            log('gradient_smoke',stage=stage,loss=float(loss.detach()),grad_norm=float(n))
    m.zero_grad(set_to_none=True)
    write('TRAIN_GATE.json',dict(passed=True,stages=[1,2],optimizer_updates=0))

def train(m):
    assert read('SMOKE_GATE.json')['passed']
    a=rows('TRAIN');grad_check(m,a[0])
    assert read('TRAIN_GATE.json')['passed']
    dev=m.get_input_embeddings().weight.device
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,betas=(.9,.999),eps=1e-8,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',init_scale=128.)
    step=0
    for stage in (1,2):
        m.train();m.config.use_cache=False
        for batch in schedule(len(a)):
            opt.zero_grad(set_to_none=True);ls=[]
            for i in batch:
                with torch.autocast('cuda',dtype=torch.float16):
                    loss=m(**training_batch(a[i],stage,dev)).loss
                assert torch.isfinite(loss),('NONFINITE_LOSS',stage,i)
                ls.append(float(loss.detach()))
                scaler.scale(loss/len(batch)).backward()
            scaler.unscale_(opt)
            norm=torch.nn.utils.clip_grad_norm_(params,1.)
            assert torch.isfinite(norm) and float(norm)>0,('BAD_GRAD',stage,float(norm))
            oldscale=scaler.get_scale();scaler.step(opt);scaler.update()
            assert scaler.get_scale()>=oldscale,'AMP_SKIPPED_UPDATE'
            step+=1
            log('optimizer_step',stage=stage,step=step,loss=sum(ls)/len(ls),
                grad_norm=float(norm),samples=len(batch),amp_scale=scaler.get_scale(),
                ids=[a[i]['id'] for i in batch],peak_reserved=torch.cuda.max_memory_reserved())
        p=OUT/('stage'+str(stage))
        assert not p.exists()
        m.save_pretrained(p,safe_serialization=True)
        w=sha(p/'adapter_model.safetensors');c=sha(p/'adapter_config.json')
        write('STAGE'+str(stage)+'.json',dict(stage=stage,steps=step,weights_sha=w,config_sha=c,model=model_identity(w,c)))
        log('checkpoint_saved',stage=stage,step=step,weights_sha=w,config_sha=c)
    assert step==38
    write('TRAIN_DONE.json',dict(optimizer_steps=step,train_rows=len(a),stages=[1,2]))

@torch.inference_mode()
def evaluate(m,t,mid,stage,view):
    name=('frozen' if stage is None else 'stage'+str(stage))+'_'+view
    a=rows('DEV');result=[];ix=[]
    for i,r in enumerate(a):
        bank=OUT/(name+'_'+str(i)+'.pt') if stage==2 else None
        z,x=evaluate_row(m,t,r,view,bank,mid)
        result.append(z)
        if x:ix.append(x)
        write(name+'_RESULTS.json',result)
        if stage==2:write(name+'_INDEX.json',ix)
        log('evaluation_row',checkpoint=name,index=i+1,total=len(a),**z)
        cleanup()
    assert len(result)==41
    log('evaluation_complete',checkpoint=name,rows=len(result),banks=len(ix))

def reset_stage2(m,t,mid):
    for view in ('archived','online'):
        name='stage2_'+view;rows_=read(name+'_RESULTS.json')
        ix={x['id']:x for x in read(name+'_INDEX.json')}
        result=[]
        for r in rows_:
            if r['id'] not in ix:
                assert r['status']=='PRIOR_GENERATION_FAILED'
                z=dict(id=r['id'],case=r['case'],view=view,status=r['status'],answer=None,same_ids=False)
            else:
                x=ix[r['id']];assert x['writer_pid']!=os.getpid()
                z=reset_row(m,t,x,OUT,mid);z['status']='OK'
            result.append(z);write(name+'_RESET.json',result);log('reset_row',**z)
            cleanup()
        assert len(result)==41

def main(phase):
    if phase=='smoke_writer':
        m,t,mid=model_load();smoke_writer(m,t,mid)
    elif phase=='smoke_receiver':
        m,t,mid=model_load();smoke_receiver(m,t,mid)
    elif phase=='train':
        assert read('SMOKE_GATE.json')['passed']
        m,t,mid=model_load(training=True);train(m)
    elif phase in ('eval_frozen','eval_stage1','eval_stage2'):
        assert read('TRAIN_DONE.json')['optimizer_steps']==38
        stage={'eval_frozen':None,'eval_stage1':1,'eval_stage2':2}[phase]
        m,t,mid=model_load(stage=stage)
        evaluate(m,t,mid,stage,'archived')
        if stage==2:evaluate(m,t,mid,stage,'online')
    elif phase=='reset_stage2':
        m,t,mid=model_load(stage=2);reset_stage2(m,t,mid)
        a={n:len(read(n+'_RESULTS.json')) for n in ('frozen_archived','stage1_archived','stage2_archived','stage2_online')}
        b={n:len(read('stage2_'+n+'_RESET.json')) for n in ('archived','online')}
        assert set(a.values())=={41} and set(b.values())=={41}
        write('PILOT_DONE.json',dict(smoke=read('SMOKE_GATE.json')['passed'],train_gate=read('TRAIN_GATE.json')['passed'],
                                     optimizer_steps=38,eval_rows=a,reset_rows=b))
    else:raise ValueError(phase)
if __name__=='__main__':
    try:main(sys.argv[1])
    except BaseException as e:
        log('FAILED',phase=sys.argv[1],error=repr(e),trace=traceback.format_exc());raise
