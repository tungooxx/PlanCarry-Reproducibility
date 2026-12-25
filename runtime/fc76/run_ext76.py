
from pathlib import Path
import os,sys,json,subprocess,time,hashlib,shutil

META=('tag','batch','phase','pid','nonce','model')
from contract_eval import arms
ARMS=set(arms)
def rd(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def validate_phase(B,u,i,ph,pid,nonces,expected_steps,model=None):
 O=B/'run'/str(i);rp=O/f'raw0_{ph}.json';bp=O/f'bank0_{ph}.json';r=rd(rp);b=rd(bp)
 assert set(r)==set(META)|{'data'} and set(b)==set(META)|{'banks'}
 assert all(r[k]==b[k] for k in META)
 assert (r['tag'],r['batch'],r['phase'],r['pid'])==(str(i),0,ph,pid)
 assert model is None or r['model']==model
 assert r['nonce'] not in nonces;nonces.add(r['nonce'])
 cases={k for k,v in u.items() if v['shard']==i};assert len(cases)==38 and set(r['data'])==set(b['banks'])==cases
 prior=rd(O/f'bank0_{ph-1}.json') if ph else None
 if ph:
  assert prior['pid']!=r['pid'] and prior['nonce']!=r['nonce'] and prior['model']==r['model']
 for k,v in r['data'].items():
  assert len(v['steps'])==expected_steps
  assert all(set(x)==ARMS for x in v['steps'])
  if not ph:
   assert v['public']==u[k]
   if expected_steps==0:assert v['rebuild_only'] is True
   assert not v['receipts']
  if ph:
   assert set(v['receipts'])==ARMS
   for mode,q in prior['banks'][k].items():
    rr=v['receipts'][mode]
    if q and 'sha' in q:
     assert rr['sha']==q['sha'] and rr['size']==q['size']
     assert rr['source_pid']==prior['pid'] and rr['source_nonce']==prior['nonce']
     assert rr['pid']==r['pid'] and rr['nonce']==r['nonce'] and rr['after']==ph-1
    else:assert rr==q
  if ph<3:assert set(b['banks'][k])==ARMS
  else:assert not b['banks'][k]
 return r['model'],{str(p.relative_to(B)):sha(p) for p in (rp,bp)}

def run():
 B=Path.cwd();u=rd(B/'public.json');assert len(u)==76
 env={**os.environ,'HF_HUB_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false','OMP_NUM_THREADS':'2','PYTHONUNBUFFERED':'1','PC_E1_REBUILD':'0'}
 ledger={};nonces=set();model=None
 for ph in range(4):
  ps=[subprocess.Popen([sys.executable,'-u','worker.py',str(i),'0',str(ph)],cwd=B,env={**env,'CUDA_VISIBLE_DEVICES':str(i)}) for i in range(2)]
  while any(p.poll() is None for p in ps):
   if any(p.poll() not in (None,0) for p in ps):
    for p in ps:
     if p.poll() is None:p.terminate()
    break
   time.sleep(3)
  assert [p.wait() for p in ps]==[0,0]
  for i in range(2):
   model,h=validate_phase(B,u,i,ph,ps[i].pid,nonces,10 if ph==0 else 1,model);ledger.update(h)
  (B/'LEDGER.json').write_text(json.dumps(ledger))
  print('EXT76_PHASE_DONE',B.name,ph,flush=True)
 assert len(ledger)==16 and len(nonces)==8
 (B/'DONE.json').write_text(json.dumps(dict(tasks=76,arms=sorted(ARMS),new_slots=152+76*13*len(ARMS),model=model,ledger=sha(B/'LEDGER.json'),public_sha=sha(B/'public.json'),protocol='Feasible_FC76')))
 print('EXT76_EVAL_COMPLETE',B.name,flush=True)
if __name__=='__main__':run()
