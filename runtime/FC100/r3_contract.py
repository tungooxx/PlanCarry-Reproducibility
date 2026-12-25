"""Frozen historical real NaturalPlan cases; matched three-revision transport experiment."""
import hashlib,json
from infeasible import is_infeasible
from pathlib import Path
CAP=256
BUDGET=1024
EPOCHS=('epoch1',)
CONTINUE_REVISIONS=10
RESET_REVISIONS=3
REVISION_SLOTS=24*len(EPOCHS)*(CONTINUE_REVISIONS+RESET_REVISIONS)
PRIOR_CALLS=24*len(EPOCHS)
P1_SLOTS=PRIOR_CALLS
TOTAL_SLOTS=PRIOR_CALLS+P1_SLOTS+REVISION_SLOTS
INPUTS={'G23':'34f8c04412985138df8ae25cb323b8227569c359b2b69da4dd844d8465a798c6','FRESH':'9eba9c8b3bc81e39da0e5eb6f81dbecb089c0d68a58e0a096e1e5ef6b305c8e2'}
ORACLES={'G23':'29fe5ad182f1a7691658650bc0f4855f5f9bcb7faab2d492a6edc78b879e66ee','FRESH':'20b3257d32a40f20f7c3b52ce299599c0d8e1c62c7ba2345d34abc035d4478a1'}
WEIGHTS={'epoch1':'d03712f031b1ef9648a4785e7d1ef7c519c558ec054670d862463c1ee85aa734'}
CONFIG='caf9f4c3b70d0b1e0bc634f01af8d53af860f051ac78b780a5e2992cd11691ff'
PARENT='48f53237f4e1cc6b5a4aeb186b9127f5c2d35a8b73ebeeda10f7030466f7e045'
BASE='Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28:nf4-double-fp16:sdpa'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,z):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(z,ensure_ascii=False,indent=2));q.replace(p)
def depths():return list(range(RESET_REVISIONS+1))
def fits(active,suffix,tail):return active+suffix+CAP+tail<=BUDGET
def fresh(pid,nonce,other_pid,other_nonce):return pid!=other_pid and nonce!=other_nonce
def next_anchor(old,new,text):return old if is_infeasible(text) else new
def retained(positions,public,anchor,end):
 assert positions==sorted(set(positions)) and positions[-1]+1==end and positions[:public]==list(range(public)) and public<=anchor<end
 assert positions[public:] and positions[public:] == list(range(positions[public],end)) and anchor in positions[public:]
 return list(range(public))+list(range(anchor,end))
def validate_public(rows):
 assert len(rows)==len({r['case'] for r in rows})==24
 assert [sum(r['shard']==s for r in rows) for s in (0,1)]==[12,12]
 assert all(r['cohort']=='PROJECTION' for r in rows)
 for r in rows:
  assert set(r)=={'case','cohort','shard','prefix_ids','public_end','drop_end','assistant_header','newline','steps','event0'} and r['shard'] in (0,1)
  assert r['case'].startswith('projected_meeting_') and r['case'].split('_')[-1].isdigit()
  assert r['assistant_header']==[151644,77091,198] and r['newline']==[198]
  assert 0<r['public_end']==r['drop_end']<len(r['prefix_ids']) and r['prefix_ids'][r['drop_end']:]==r['assistant_header']
  e=r['event0'];assert set(e)=={'depth','field','delta','observation','suffix'} and (e['depth'],e['field'],e['delta'])==(0,'opening',15) and e['observation'].startswith('EVENT0:') and e['suffix'][-3:]==r['assistant_header']
  assert len(r['prefix_ids'])+CAP+len(r['newline'])+len(e['suffix'])+CAP+len(r['newline'])<=BUDGET
  assert fits(len(r['prefix_ids']),0,len(r['newline']))
  assert [s['depth'] for s in r['steps']]==list(range(1,CONTINUE_REVISIONS+1))
  for s in r['steps']:
   assert set(s)=={'depth','field','delta','observation','suffix'} and s['field'] in ('opening','closing','travel','duration') and type(s['delta']) is int and s['delta']!=0
   assert s['suffix'][-len(r['assistant_header']):]==r['assistant_header'] and s['observation'].startswith('EVENT'+str(s['depth'])+':')
 return rows
def verify_checkpoint(root,name):
 assert name in EPOCHS
 p=Path(root)/'checkpoints'/name;m=read(p/'STAGE2.json')
 pins=read(Path(root)/'params.json')
 if 'kd_manifest' in pins:
  assert m['epoch']==1 and m['step']==78 and m['arm']=='R3' and not m['partial']
  assert all(m[k]==pins[k] for k in ('parent','kd_manifest','reader_sha','model'))
  assert sha(Path(root)/'reader.pt')==pins['reader_sha']
  assert sha(p/'stage2/adapter_model.safetensors')==m['weights_sha']
  assert sha(p/'stage2/adapter_config.json')==m['config_sha']
  assert m['model']==BASE+':'+m['weights_sha']+':'+m['config_sha']
  return m
 assert m['epoch']==int(name[5:]) and m['step']==78*m['epoch'] and m['parent']==PARENT
 assert m['weights_sha']==WEIGHTS[name] and m['config_sha']==CONFIG and m['model']==BASE+':'+WEIGHTS[name]+':'+CONFIG
 assert sha(p/'stage2/adapter_model.safetensors')==WEIGHTS[name] and sha(p/'stage2/adapter_config.json')==CONFIG
 return m

WEIGHTS={'epoch1':'b7294140c069616aac8ef5d45618dd6414b0231b84af871a1a17dae6b43743cf'}
CONFIG='749f96c6f1bb42bada5880eabfc9a200e57c0989ca893869bfdade0b552f024e'
