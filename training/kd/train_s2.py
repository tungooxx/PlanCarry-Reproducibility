"""Two synchronized T4 workers; exact recurrent bank adjoints and joint transport."""
import os
LOCAL=int(os.environ['LOCAL_RANK']);visible=os.environ.get('CUDA_VISIBLE_DEVICES','0,1').split(',')
assert len(visible)==2 and LOCAL in (0,1)
os.environ['CUDA_VISIBLE_DEVICES']=visible[LOCAL]
import collections,gc,hashlib,json,math,random,subprocess,time
from pathlib import Path
import torch
import torch.distributed as dist
from transformers import AutoModelForCausalLM,BitsAndBytesConfig
from peft import PeftModel,prepare_model_for_kbit_training
from direct_runtime import State,sha
from persisted_train import train_row,forward_segment,state_loss
from checkpoint_layers import install_cache_safe_checkpointing
from segments import split_row
from balanced import coefficients,group
from contract import read_rows,make_schedule,SEED,STEPS,EPOCHS,TRAIN_ROWS,VAL_ROWS,TRAIN_BOUNDARIES,VAL_BOUNDARIES,TRAIN_TARGETS,VAL_TARGETS,handoff_view
import pilot
R=Path(__file__).resolve().parent;OUT=R/'outputs'
PARENT_W='48f53237f4e1cc6b5a4aeb186b9127f5c2d35a8b73ebeeda10f7030466f7e045'
PARENT_C='84d3a1d1696e39e11043ade946d66ef939d71fd1c292d15e69171f88033dc6c5'
TRAIN_SHA='1223a2522fcc5bc2de5f5ffde6c233df1a2315c5c6c491f5d7a864a12e778312'
VAL_SHA='f547515659a21556aee42faadedc0e8781b2f5a20c5adcd93f0e5da022ef931b'
SCHED_SHA='3cc9502cc2d6c4c435d585dcf647abf4455b0ddb9e29f2f6f205c6cd74cb7a4d'
LR=2e-5
STATE_LAMBDA=.2
STATE_WEIGHT=STATE_LAMBDA*STEPS/475
STATE_FILES={'TRAIN_STATE_PROBES.json': '60e1845af725d3519a40bceef94321603a43fa425ea52c67ad83747b0ddde791', 'VAL_STATE_PROBES.json': '2b77a72a3f0b840da8dbe099af30a4e0a4525897ca8da90f90d84aa7d54642a8', 'STATE_REPORT.json': '57a2eb19081f7bb0961259cfbd0b615c6c64b32ad7e6a936dbcfd3c837300ec4'}
def attach_probes(rows,split):
 probes=read(R/f'{split}_STATE_PROBES.json')
 assert set(probes)<={r['id'] for r in rows}
 count=tokens=0
 for r in rows:
  r['state_probes']=probes.get(r['id'],{})
  for depth,probe in r['state_probes'].items():
   assert r['source']=='IPC' and 1<=int(depth)<len(r['boundaries'])
   assert probe['prompt_ids'] and probe['answer_ids']
   count+=1;tokens+=len(probe['answer_ids'])
 assert (count,tokens)==((475,7120) if split=='TRAIN' else (59,908))
 return count

def log(tag,**kw):
 x=dict(tag=tag,rank=dist.get_rank(),pid=os.getpid(),time=time.time(),**kw)
 line=json.dumps(x,ensure_ascii=False)
 with (OUT/f'trace_rank{dist.get_rank()}.jsonl').open('a') as f:
  f.write(line+'\n');f.flush();os.fsync(f.fileno())
 print(line,flush=True)
def write(p,x):
 p=Path(p);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False));os.replace(tmp,p)
def read(p):return json.loads(Path(p).read_text())
def load_model():
 assert torch.cuda.device_count()==1 and 'T4' in torch.cuda.get_device_name(0)
 p=R/'parent'
 assert sha(p/'adapter_model.safetensors')==PARENT_W
 assert sha(p/'adapter_config.json')==PARENT_C
 torch.manual_seed(SEED)
 m=AutoModelForCausalLM.from_pretrained(pilot.REPO,revision=pilot.REV,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16,device_map={'':0},quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16),attn_implementation='sdpa')
 assert m.config.hidden_size==3584 and m.config.num_hidden_layers==28
 m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=False)
 m=PeftModel.from_pretrained(m,str(p),is_trainable=True)
 c=m.peft_config['default']
 assert c.r==8 and c.lora_alpha==16 and c.lora_dropout==.05
 m.train();m.config.use_cache=True;assert not m.is_gradient_checkpointing
 checkpoint_layers=install_cache_safe_checkpointing(m)
 assert checkpoint_layers==28
 log('cache_safe_checkpointing_installed',layers=checkpoint_layers,offload=False)
 named=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
 assert sum(p.numel() for _,p in named)==20185088 and all('lora_' in n for n,p in named)
 params=[p for _,p in named]
 for p in params:dist.broadcast(p.data,src=0)
 log('model_loaded',checkpoint=PARENT_W,config=PARENT_C,params=sum(p.numel() for p in params),gpu=torch.cuda.get_device_name(0),torch=torch.__version__)
 return m,params
def allreduce_grads(params):
 # Loss coefficients already global. SUM, never average across ranks again.
 f=torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
 dist.all_reduce(f,op=dist.ReduceOp.SUM)
 offset=0
 for p in params:
  p.grad=f[offset:offset+p.numel()].view_as(p).clone();offset+=p.numel()
 assert offset==f.numel()
def gather(x):
 a=[None]*dist.get_world_size();dist.all_gather_object(a,x);return a
def peak(r):
 n=0;peak=0
 for s in split_row(r):
  n+=s['end']-s['start'];peak=max(peak,n)
  if s['drop']:n-=s['drop'][1]-s['drop'][0]
 return peak
def check_gate(m,params,rows,plan,work,get_kd):
 rank=dist.get_rank()
 order=sorted(rows,key=lambda r:(peak(r),len(r['input_ids']),r['id']),reverse=True)
 r=order[0] if rank==0 else max((r for r in rows if r['id']!=order[0]['id']),key=lambda r:(len(r['input_ids']),len(r['boundaries']),r['id']))
 modes=r['handoff_views'][rank]
 m.zero_grad(set_to_none=True)
 with torch.random.fork_rng(devices=[0]):
  q=train_row(m,r,work,'S2:quantized_gate:'+str(rank),verify_replay=True,segment_weights=coefficients(split_row(r),plan),handoffs=modes,state_weight=STATE_WEIGHT,kd=get_kd(r))
  g=torch.nn.utils.clip_grad_norm_(params,1.)
  assert torch.isfinite(g) and float(g)>0
 assert q['banks']==len(r['boundaries']) and q['live_checks']==modes.count('LIVE') and min(q['bank_adjoint_l1'])>0
 assert q['state_probe_count']==len(r.get('state_probes',{})) and all(x['bank_grad_l1']>0 for x in q['state_stats'])
 log('quantized_gradient_gate',id=r['id'],peak_tokens=peak(r),grad_norm=float(g),**q)
 m.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
 gates=gather(dict(rank=rank,id=r['id'],peak=peak(r),grad_norm=float(g),banks=q['banks'],replay_max_abs=q['replay_max_abs'],live_checks=q['live_checks']))
 if rank==0:write(OUT/'TRAIN_GATE.json',dict(passed=True,optimizer_steps=0,gates=gates))
 dist.barrier()
@torch.no_grad()
def val_loss(m,rows,epoch):
 m.eval();local=[]
 for i in range(dist.get_rank(),len(rows),2):
  r=rows[i];s=State();ss=split_row(r);stats=[];state_stats=[]
  for seg in ss:
   s,l=forward_segment(m,s,r,seg,True)
   assert torch.isfinite(l)
   stats.append(dict(depth=seg['depth'],tokens=seg['targets'],sum_ce=float(l),mean_ce=float(l)/seg['targets']))
   probe=r['state_probes'].get(str(seg['depth']))
   if probe:
    al,an=state_loss(m,s,probe);assert torch.isfinite(al)
    state_stats.append(dict(depth=seg['depth'],tokens=an,sum_ce=float(al),mean_ce=float(al)/an))
  n=sum(x['tokens'] for x in stats);z=dict(id=r['id'],family=r['family'],loss=sum(x['sum_ce'] for x in stats)/n,tokens=n,segments=stats,state_stats=state_stats)
  local.append(z);log('validation_row',epoch=epoch,**z);del s,l
 allrows=[z for part in gather(local) for z in part];assert len(allrows)==len(rows)==VAL_ROWS and {z['id'] for z in allrows}=={r['id'] for r in rows}
 m.train()
 if dist.get_rank()==0:write(OUT/f'VAL_EPOCH{epoch}.json',allrows)
 aux=[q for z in allrows for q in z['state_stats']]
 assert len(aux)==59 and sum(q['tokens'] for q in aux)==908
 return dict(val_loss=sum(z['loss'] for z in allrows)/VAL_ROWS,val_token_loss=sum(z['loss']*z['tokens'] for z in allrows)/sum(z['tokens'] for z in allrows),val_rows=VAL_ROWS,val_tokens=sum(z['tokens'] for z in allrows),val_state_loss=sum(q['mean_ce'] for q in aux)/len(aux),val_state_token_loss=sum(q['sum_ce'] for q in aux)/908,val_state_probes=len(aux),val_state_tokens=908)
def save(m,opt,scaler,epoch,step,batch_pos,metrics,partial=False):
 rank=dist.get_rank()
 rng=gather(dict(rank=rank,python=random.getstate(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
 if rank==0:
  name=f'progress_step{step:03d}' if partial else f'epoch{epoch}'
  p=OUT/name;tmp=OUT/(name+'.tmp');tmp.mkdir(exist_ok=False)
  m.save_pretrained(tmp,safe_serialization=True)
  torch.save(dict(optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng,epoch=epoch,step=step,batch_pos=batch_pos,schedule_sha=SCHED_SHA,parent=PARENT_W,**KD_INFO),tmp/'resume_state.pt')
  from reader import save_reader
  meta=dict(reader_sha=save_reader(m,tmp),epoch=epoch,step=step,batch_pos=batch_pos,partial=partial,parent=PARENT_W,schedule_sha=SCHED_SHA,weights_sha=sha(tmp/'adapter_model.safetensors'),config_sha=sha(tmp/'adapter_config.json'),resume_sha=sha(tmp/'resume_state.pt'),**metrics,**KD_INFO)
  assert meta['weights_sha']!=PARENT_W
  write(tmp/'CHECKPOINT.json',meta);os.replace(tmp,p)
  log('checkpoint_saved',directory=name,**meta)
 else:meta=None
 a=[meta];dist.broadcast_object_list(a,src=0);dist.barrier();return a[0]
def telemetry():
 q=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True)
 return q.stdout.strip().splitlines() if q.returncode==0 else ['UNAVAILABLE']
KD_INFO={}
def main():
 global OUT,KD_INFO
 import argparse
 parser=argparse.ArgumentParser()
 mode=parser.add_mutually_exclusive_group()
 mode.add_argument('--prepare-kd',type=Path)
 mode.add_argument('--kd-dir',type=Path)
 parser.add_argument('--arm',choices=['R2','R3'])
 args=parser.parse_args()
 if args.prepare_kd:
  if args.arm:parser.error('teacher preparation requires no student arm')
 elif not args.arm or (args.arm=='R3') != bool(args.kd_dir):
  parser.error('R2 takes no targets. R3 requires --kd-dir')
 folder=args.prepare_kd or args.kd_dir
 OUT=R/('outputs_teacher' if args.prepare_kd else 'outputs_'+args.arm)
 torch.cuda.set_device(0);dist.init_process_group('nccl');rank=dist.get_rank();world=dist.get_world_size()
 assert world==2 and rank==LOCAL
 if rank==0:OUT.mkdir(exist_ok=False)
 dist.barrier()
 work=Path('/kaggle/temp/PLANCARRY_S2_TRAIN')/f'rank{rank}';work.mkdir(parents=True,exist_ok=True)
 assert sha(R/'TRAIN_ENCODED.jsonl')==TRAIN_SHA and sha(R/'VAL_ENCODED.jsonl')==VAL_SHA and sha(R/'SCHEDULE.json')==SCHED_SHA
 rows=read_rows(R/'TRAIN_ENCODED.jsonl');val=read_rows(R/'VAL_ENCODED.jsonl')
 assert len(rows)==TRAIN_ROWS and len(val)==VAL_ROWS and {r['id'] for r in rows}.isdisjoint(r['id'] for r in val)
 assert sum(len(r['boundaries']) for r in rows)==TRAIN_BOUNDARIES and sum(len(r['boundaries']) for r in val)==VAL_BOUNDARIES
 schedule=read(R/'SCHEDULE.json');assert schedule==make_schedule(rows)
 assert all(sha(R/n)==h for n,h in STATE_FILES.items())
 attach_probes(rows,'TRAIN');attach_probes(val,'VAL')
 plan=schedule['depth_plan'];m,params=load_model()
 get_kd=lambda r:None
 if folder:
  import kd_store
  meta=kd_store.metadata(m,pilot.BASE,PARENT_W,PARENT_C,TRAIN_SHA,SCHED_SHA)
  assert all(x==meta for x in gather(meta))
  if args.prepare_kd:
   if rank==0:folder.mkdir(parents=True,exist_ok=False)
   dist.barrier()
   m.eval().requires_grad_(False)
   parts=gather(kd_store.build_part(folder,rows,meta,m,rank,world))
   if rank==0:
    entries={k:v for part in parts for k,v in part.items()}
    assert len(entries)==TRAIN_ROWS
    summary={k:sum(v[k] for v in entries.values()) for k in ('too_long','segments','tokens','mass')}
    write(folder/'manifest.json',dict(meta=meta,rows=entries,summary=summary))
    log('teacher_complete',**summary)
   dist.barrier()
   dist.destroy_process_group()
   return
  from cache_policy import open_verified
  get_kd,KD_INFO=open_verified(folder,rows,meta)
  assert all(x==KD_INFO for x in gather(KD_INFO))
  log('kd_verified',**KD_INFO)
  # Observe a fixed train-only sample before reader installation or optimization.
  from diagnostics import audit_part,annotate
  labels={}
  for part in gather(audit_part(m,rows,get_kd,rank,world)):
   labels.update(part)
  if rank==0:
   write(OUT/'TEACHER_DIAGNOSTICS.json',dict(manifest=KD_INFO['kd_manifest'],teacher=PARENT_W,train=TRAIN_SHA,labels=labels,sample_rows=64))
  get_kd=annotate(get_kd,labels)
  KD_INFO.update(teacher_diagnostic_rows=len(labels),teacher_diagnostic_sha=sha(OUT/'TEACHER_DIAGNOSTICS.json') if rank==0 else None)
  obj=[KD_INFO['teacher_diagnostic_sha']]
  dist.broadcast_object_list(obj,src=0)
  KD_INFO['teacher_diagnostic_sha']=obj[0]

 from reader import install
 rp=list(install(m).parameters())
 assert sum(p.numel() for p in rp)==3211264
 for p in rp:dist.broadcast(p.data,src=0)
 params.extend(rp)
 KD_INFO.update(arm=args.arm,reader_code_sha=sha(R/"reader.py"),reader_rank=8,reader_alpha=16)
 check_gate(m,params,rows,plan,work,get_kd)
 opt=torch.optim.AdamW(params,lr=LR,betas=(.9,.999),eps=1e-8,weight_decay=.01)
 scaler=torch.amp.GradScaler('cuda',init_scale=128.)
 torch.manual_seed(SEED+rank);random.seed(SEED+rank)
 log('train_start',epochs=EPOCHS,rows=len(rows),validation_rows=len(val),boundaries_per_epoch=TRAIN_BOUNDARIES,total_steps=STEPS*EPOCHS,lr=LR,world=world,depth_plan=plan,parent=PARENT_W,transport='joint LIVE/DISK, exact VJP',state_lambda=STATE_LAMBDA,state_coefficient=STATE_WEIGHT,state_probes_per_epoch=475,state_targets_per_epoch=7120)
 step=0;history=[]
 for ep in range(1,EPOCHS+1):
  seen=[];sums=collections.Counter();depth=collections.Counter();family_ce=collections.defaultdict(lambda:[0.,0])
  for batch_pos,parts in enumerate(schedule['epochs_schedule'][str(ep)],1):
   tic=time.monotonic();mine=parts[rank];assert mine
   opt.zero_grad(set_to_none=True);local=[]
   for i in mine:
    r=rows[i];ss=split_row(r);weights=coefficients(ss,plan);modes=r['handoff_views'][handoff_view(ep)]
    q=train_row(m,r,work,f'S2:e{ep}:step{step+1}:rank{rank}:row{i}',scale_loss=scaler.scale,segment_weights=weights,handoffs=modes,state_weight=STATE_WEIGHT,kd=get_kd(r))
    assert q['banks']==len(modes) and q['handoffs']==modes and all(x>0 and math.isfinite(x) for x in q['bank_adjoint_l1'])
    assert q['state_probe_count']==len(r['state_probes'])
    log('training_row',epoch=ep,step=step+1,id=r['id'],family=r['family'],row_index=i,logical_tokens=len(r['input_ids']),**q)
    with (OUT/f'row_rank{rank}.jsonl').open('a') as out:
     out.write(json.dumps(dict(epoch=ep,step=step+1,row_index=i,family=r['family'],source=r.get('source'),transport=modes,grad_scale=scaler.get_scale(),gpu_allocated=torch.cuda.memory_allocated(),gpu_reserved=torch.cuda.memory_reserved(),**q))+'\n')
    local.append(dict(kd_diagnostics=[dict(z,source=r.get('source'),family=r['family'],row_id=r['id'],amp_scale=scaler.get_scale()) for z in q['segments'] if z.get('kd_tokens',0)],kd_grad=sum(z.get('reader_kd_scaled_norm',0.) for z in q['segments']),kd_tokens=sum(z.get('kd_tokens',0) for z in q['segments']),kd_objective=sum(z.get('kd_objective',0.) for z in q['segments']),i=i,id=r['id'],family=r['family'],loss=q['loss'],objective=q['objective_loss'],mass=q['objective_mass'],banks=q['banks'],live=modes.count('LIVE'),disk=modes.count('DISK'),tokens=q['supervised_tokens'],input_tokens=len(r['input_ids']),bytes=q['serialized_bytes'],state_probes=q['state_probe_count'],state_tokens=q['state_targets'],state_objective=q['state_objective'],state_mass=q['state_mass'],state_sum_ce=sum(s['sum_ce'] for s in q['state_stats']),depth_mass={g:sum(w for s,w in zip(ss,weights) if group(s['depth'])==g) for g in plan['mass']}))
   allreduce_grads(params);scaler.unscale_(opt)
   if rank==0:
    with torch.no_grad():
     norms={k:float(torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm() for n,p in m.named_parameters() if p.grad is not None and (('pc_reader' not in n) if k=='core' else ('pc_reader' in n and k in n))]))) for k in ('core','q_proj','o_proj')}
    log('unscaled_preclip',epoch=ep,step=step+1,grad_norms=norms)
   gn=torch.nn.utils.clip_grad_norm_(params,1.);assert torch.isfinite(gn) and float(gn)>0,'NONFINITE_OR_ZERO_REDUCED_GRAD'
   old=scaler.get_scale();scaler.step(opt);scaler.update();assert scaler.get_scale()>=old,'AMP_SKIPPED_UPDATE'
   stats=[q for part in gather(local) for q in part];assert sorted(q['i'] for q in stats)==sorted(parts[0]+parts[1])
   step+=1;seen.extend(q['id'] for q in stats)
   for q in stats:
    for k in ('kd_grad','kd_tokens','kd_objective','loss','objective','mass','banks','live','disk','tokens','input_tokens','bytes','state_probes','state_tokens','state_objective','state_mass','state_sum_ce'):sums[k]+=q[k]
    for g,v in q['depth_mass'].items():depth[g]+=v
    family_ce[q['family']][0]+=q['loss'];family_ce[q['family']][1]+=1
   dt=time.monotonic()-tic
   if rank==0 and args.arm=='R3':
    with (OUT/'KD_DIAGNOSTICS.jsonl').open('a') as out:
     for item in stats:
      for z in item['kd_diagnostics']:
       out.write(json.dumps(dict(epoch=ep,step=step,**z))+'\n')
   log('optimizer_step',epoch=ep,step=step,total_steps=STEPS*EPOCHS,loss=sum(q['loss'] for q in stats)/len(stats),objective_loss=sum(q['objective'] for q in stats),objective_mass=sum(q['mass'] for q in stats),grad_norm=float(gn),lr=LR,samples=len(stats),local_samples=len(local),ids=[q['id'] for q in local],banks=sum(q['banks'] for q in stats),seconds=dt,input_tokens=sum(q['input_tokens'] for q in stats),tokens_per_second=sum(q['input_tokens'] for q in stats)/dt,amp_scale=scaler.get_scale(),peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),skipped_updates=0,state_probes=sum(q['state_probes'] for q in stats),state_tokens=sum(q['state_tokens'] for q in stats),state_objective=sum(q['state_objective'] for q in stats),state_mass=sum(q['state_mass'] for q in stats))
   if rank==0:
    write(OUT/'PROGRESS.json',dict(epoch=ep,step=step,total_steps=STEPS*EPOCHS,rows_seen_epoch=len(seen),boundaries_seen_epoch=sums['banks'],train_loss=sums['loss']/len(seen),last_grad_norm=float(gn),state_probes_seen=sums['state_probes'],state_tokens_seen=sums['state_tokens'],state_loss=sums['state_sum_ce']/sums['state_tokens'] if sums['state_tokens'] else None))
    if step%10==0:log('gpu_telemetry',values=telemetry())
   if batch_pos%15==0 and batch_pos<STEPS:
    save(m,opt,scaler,ep,step,batch_pos,dict(train_loss=sums['loss']/len(seen),rows=len(seen),banks=sums['banks']),partial=True)
  assert step==ep*STEPS and len(seen)==len(set(seen))==TRAIN_ROWS and set(seen)=={r['id'] for r in rows}
  assert sums['banks']==TRAIN_BOUNDARIES and sums['tokens']==TRAIN_TARGETS
  assert sums['state_probes']==475 and sums['state_tokens']==7120 and abs(sums['state_mass']/STEPS-STATE_LAMBDA)<1e-9
  assert (sums['live'],sums['disk'])==tuple(sum(r['handoff_views'][handoff_view(ep)].count(mode) for r in rows) for mode in ('LIVE','DISK'))
  assert all(abs(depth[k]/STEPS-plan['mass'][k])<1e-9 for k in depth)
  # Save before validation, so failure of later scoring/validation cannot lose an epoch.
  metrics=dict(train_loss=sums['loss']/TRAIN_ROWS,objective_loss=sums['objective']/STEPS,rows=TRAIN_ROWS,banks=TRAIN_BOUNDARIES,supervised_tokens=TRAIN_TARGETS,live=sums['live'],disk=sums['disk'],serialized_bytes=sums['bytes'],observed_depth_mass={k:v/STEPS for k,v in depth.items()},family_loss={k:v[0]/v[1] for k,v in family_ce.items()},state_probes=sums['state_probes'],state_tokens=sums['state_tokens'],state_token_loss=sums['state_sum_ce']/7120,state_probe_mean_loss=sums['state_objective']/(STEPS*STATE_LAMBDA),state_objective=sums['state_objective']/STEPS,state_mass=sums['state_mass']/STEPS)
  if folder and not sums['kd_grad']>0:raise RuntimeError('no reader KD gradient')
  if folder:metrics.update(kd_scaled_norm_sum=sums['kd_grad'],kd_tokens=sums["kd_tokens"],kd_objective=sums["kd_objective"]/STEPS)
  meta=save(m,opt,scaler,ep,step,STEPS,metrics)
  v=val_loss(m,val,ep);assert v['val_tokens']==VAL_TARGETS
  e=dict(epoch=ep,step=step,**metrics,**v,checkpoint=meta);history.append(e)
  if rank==0:write(OUT/'EPOCHS.json',history)
  log('epoch_complete',**e)
 if rank==0:
  write(OUT/'TRAIN_DONE.json',dict(epochs=EPOCHS,steps=STEPS*EPOCHS,world=2,train_rows=TRAIN_ROWS,visits=TRAIN_ROWS*EPOCHS,banks=TRAIN_BOUNDARIES*EPOCHS,supervised_tokens=TRAIN_TARGETS*EPOCHS,history=history,schedule_sha=SCHED_SHA,parent=PARENT_W,state_lambda=STATE_LAMBDA,state_probes=475*EPOCHS,state_targets=7120*EPOCHS))
  print('S2_TRAIN_COMPLETE',flush=True)
 dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
