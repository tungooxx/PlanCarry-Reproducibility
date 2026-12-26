"""Prepare archived release assets, run the frozen FC100 protocol and score outputs."""
import argparse, hashlib, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

def prepare(assets, work, replay=False):
    pins = read(ROOT/'assets.json')
    pins={k:v for k,v in pins.items() if (k.startswith('FC100') if replay else k!='FC100-predictions.zip')}
    for name, expected in pins.items():
        if sha(assets/name) != expected:
            raise ValueError(name)
    work.mkdir(parents=True, exist_ok=False)
    for name in pins:
        folder = ('eval' if name=='FC100-predictions.zip' else 'fc' if name=='FC100.zip' else 'eval' if name=='reader-e1.zip'
                  else 'kd' if 'verify' in name else 'training')
        with zipfile.ZipFile(assets/name) as archive:
            archive.extractall(work/folder)
    if replay:
        shutil.copyfile(work/'fc/model/public.json',work/'eval/public.json')
        return score(work)
    for src,dst in [('runtime/FC100','eval'),('training/kd','training'),
                    ('training/stage1','training/stage1_payload')]:
        shutil.copytree(ROOT/src,work/dst,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    tr=work/'training'
    shutil.copyfile(work/'kd/TRAIN_ENCODED.jsonl',tr/'TRAIN_ENCODED.jsonl')
    for name,digest in read(tr/'source_hashes.json').items():
        assert sha(tr/name)==digest, name
    manifest=read(work/'kd/manifest.json')
    assert len(manifest['rows'])==617
    for item in manifest['rows'].values():
        assert sha(work/'kd'/item['file'])==item['sha']
    for name,key in [('parent/adapter_model.safetensors','weights'),('parent/adapter_config.json','adapter'),
                     ('TRAIN_ENCODED.jsonl','train'),('SCHEDULE.json','schedule')]:
        assert sha(tr/name)==manifest['meta'][key]
    model=work/'fc/model'
    assert sha(model/'public.json')==(model/'public.sha256').read_text().strip()
    shutil.copyfile(model/'public.json',work/'eval/public.json')
    meta=read(work/'eval/checkpoints/epoch1/STAGE2.json')
    for name,key in [('reader.pt','reader_sha'),('checkpoints/epoch1/stage2/adapter_model.safetensors','weights_sha'),
                     ('checkpoints/epoch1/stage2/adapter_config.json','config_sha')]:
        assert sha(work/'eval'/name)==meta[key]
    assert meta['parent']==manifest['meta']['weights'] and meta['step']==78
    print('Verified Reader E1, parent, teacher targets and FC100')

def run(mode,work):
    if not Path('/kaggle/working').is_dir():
        raise RuntimeError('The archived GPU protocol requires Kaggle')
    from huggingface_hub import snapshot_download
    snapshot_download('Qwen/Qwen2.5-7B-Instruct',revision='a09a35458c702b33eeacc393d103063234e8bc28',
                      allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2')
    train=['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
    directory,args={
        's1':('training/stage1_payload',train+['train_stage1_six.py']),
        'kd':('training',train+['train_s2.py','--arm','R3','--kd-dir',str(work/'kd')]),
        'fc100':('eval',['evaluate.py'])}[mode]
    subprocess.run([sys.executable,*args],env=env,cwd=work/directory,check=True)

def score(work):
    sys.path.insert(0,str(ROOT/'scoring'))
    from score_p0p1 import valid, task
    from native import assess
    from aggregate import aggregate
    gold={x['case']:x for x in read(work/'fc/scorer/oracle.json')}
    public=read(work/'eval/public.json')
    rows=[]
    import contextlib,io
    def native(text,facts):
        with contextlib.redirect_stdout(io.StringIO()):
            return int(assess(text,task(facts),0)['native']) if text else 0
    for rank in ('0','1'):
        for phase in range(4):
            raw=read(work/'eval/run'/rank/f'raw0_{phase}.json')['data']
            for case,v in raw.items():
                if not phase:
                    assert v['public']==public[case]
                for idx,step in enumerate(v['steps']):
                    j=phase or idx+1
                    oracle=gold[case]['steps'][j-1]
                    assert oracle['feasible'] and oracle['observation']==public[case]['steps'][j-1]['observation']
                    for method,q in step.items():
                        text=q['output']['text'] if q['status']=='OK' else ''
                        rows.append(dict(case=case,policy=method,j=j,phase='R' if phase else 'C',
                          status=q['status'],semantic=valid(q,oracle['facts']),
                          native=native(text,oracle['facts']),
                          false_infeasible=int('INFEASIBLE' in text.upper())))
    assert len(rows)==3900 and len({(x['case'],x['policy'],x['phase'],x['j']) for x in rows})==3900
    (work/'scores.json').write_text(json.dumps(rows))
    print(list(aggregate(rows)))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['replay','prepare','s1','kd','fc100','score'])
    parser.add_argument('--assets',type=Path,default=Path('assets'))
    parser.add_argument('--work',type=Path,default=Path('work'))
    a=parser.parse_args()
    if a.mode in ('prepare','replay'):prepare(a.assets,a.work,a.mode=='replay')
    elif a.mode=='score':score(a.work)
    else:run(a.mode,a.work.resolve())

