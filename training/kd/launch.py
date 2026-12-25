from pathlib import Path
import json
sources={n: (Path(__file__).parent/n).read_text() for n in list(json.loads((Path(__file__).parent/'source_hashes.json').read_text()))+['source_hashes.json']}
import sys,os,subprocess,json,hashlib,shutil,zipfile,time,platform
from pathlib import Path as P
root=P('/kaggle/working/R3')
root.mkdir(exist_ok=True)
os.chdir(root)
for name,source in sources.items():(root/name).write_text(source)
inputs=P('/kaggle/input')
for name in ['r3inputs.zip','targets.zip']:
 for z in inputs.rglob(name):
  with zipfile.ZipFile(z) as f:f.extractall('/kaggle/temp/'+name[:-4])
def locate(name):
 return next(p for d in (inputs,P('/kaggle/temp')) for p in d.rglob(name) if p.is_file())
for name in ['parent/adapter_config.json','parent/adapter_model.safetensors','TRAIN_ENCODED.jsonl','VAL_ENCODED.jsonl','SCHEDULE.json','TRAIN_STATE_PROBES.json','VAL_STATE_PROBES.json','STATE_REPORT.json']:
 dest=root/name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(locate(dest.name),dest)
manifest=locate('manifest.json')
assert hashlib.sha256(manifest.read_bytes()).hexdigest()=='a54ca1ef740da18a94c56e9d7b1dd93e2b001387511e30a861a936de335e9b5f'
kd=manifest.parent
env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2',PYTHONUNBUFFERED='1')
def run(args,log):
 with open(log,'w') as f:
  p=subprocess.Popen([sys.executable,'-u']+args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  for l in p.stdout:
   f.write(l);f.flush()
   if len(l)<3000:print(l.rstrip(),flush=True)
   elif 'optimizer_step' in l:print(l[:500],flush=True)
  if p.wait():raise RuntimeError(log+' failed')
run(['-m','pip','install','--quiet','--disable-pip-version-check','transformers==4.57.1','accelerate==1.11.0','peft==0.18.0','bitsandbytes==0.48.2','huggingface_hub==0.36.0','sentencepiece'],'install.log')
run(['-c',"""import torch,subprocess,importlib.metadata as im,json,sys
from pathlib import Path
gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
info=dict(gpus=gpus,python=sys.version,torch=str(torch.__version__),cuda=torch.version.cuda,packages={k:im.version(k) for k in ['transformers','accelerate','peft','bitsandbytes','huggingface_hub']},gpu_info=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True))
print(json.dumps(info));Path('environment.json').write_text(json.dumps(info))
assert len(gpus)==2 and all('T4' in n for n in gpus)
assert info['torch']=='2.11.0+cu130'
import bitsandbytes,peft
from huggingface_hub import snapshot_download
from pilot import REPO,REV
import time
for i in range(3):
 try:
  path=snapshot_download(REPO,revision=REV,allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
  assert Path(path).name==REV
  print('MODEL_READY',REV);break
 except Exception:
  if i==2:raise
  time.sleep(8)
"""],'preflight.log')
env['HF_HUB_OFFLINE']='1'
try:
 run(['-m','torch.distributed.run','--standalone','--nproc_per_node=2','train_s2.py','--arm','R3','--kd-dir',str(kd)],'training.log')
 assert P('outputs_R3/TRAIN_DONE.json').exists()
finally:
 diag=P('outputs_R3/KD_DIAGNOSTICS.jsonl')
 if diag.exists():subprocess.run([sys.executable,'summarize_diagnostics.py',str(diag)])
