"""Train S1, generate teacher targets, train R3 and score the resulting E1."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from reproduce import ROOT, read, sha, score

REV = 'a09a35458c702b33eeacc393d103063234e8bc28'
REPO = 'Qwen/Qwen2.5-7B-Instruct'
BASE = f'{REPO}@{REV}:nf4-double-fp16:sdpa'
FILES = {'adapter_model.safetensors':'weights_sha', 'adapter_config.json':'config_sha'}

def write(path, data):
    path.write_text(json.dumps(data, indent=2))

def setup(work, assets, tokenizer, fc):
    from dataset.generate import build
    data = assets/'pipeline-data.zip'
    assert sha(data) == (ROOT/'pipeline-data.sha256').read_text().strip()
    tr = work/'training'
    work.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(data) as z:
        z.extractall(tr)
    for src, dst in [('training/kd',tr), ('training/stage1',tr/'stage1_payload'),
                     ('runtime/FC100',work/'eval')]:
        shutil.copytree(ROOT/src, dst, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('__pycache__'))
    for name, digest in read(tr/'source_hashes.json').items():
        assert sha(tr/name) == digest, name
    shutil.copyfile(ROOT/'fresh_kd.py', tr/'fresh_kd.py')
    with zipfile.ZipFile(fc) as z:
        for name in ['model/events.json','model/public.sha256','scorer/oracle.json']:
            z.extract(name, work/'fc')
    model = work/'fc/model'
    build(model, tokenizer)
    public = read(model/'public.json')
    gold = read(work/'fc/scorer/oracle.json')
    assert len(gold) == len(public) == 100 and {v['case'] for v in gold} == set(public)
    for i in (0,1):
        assert sum((r['batch'],r['shard']) == (0,i) for r in public.values()) == 50
    for row in gold:
        assert len(row['steps']) == 10
        for event, step in zip(row['steps'],public[row['case']]['steps']):
            assert event['feasible'] and event['observation'] == step['observation']
    shutil.copyfile(model/'public.json', work/'eval/public.json')
    write(work/'inputs.json',dict(fc=sha(fc),public=sha(model/'public.json'),
          tokenizer=sha(tokenizer),training=sha(data)))

def transfer(src, dest, meta):
    dest.mkdir(parents=True)
    for name, key in FILES.items():
        shutil.copyfile(src/name, dest/name)
        assert sha(dest/name) == meta[key], name

def parent(tr):
    src = tr/'stage1_payload/outputs/epoch6'
    meta = read(src/'CHECKPOINT.json')
    assert meta['epoch'] == read(src.parent/'TRAIN_DONE.json')['epochs'] == 6
    transfer(src, tr/'parent', meta)
    write(tr/'parent/CHECKPOINT.json',meta)
    return meta

def targets(work, s1):
    folder = work/'kd'
    m = read(folder/'manifest.json')
    assert len(m['rows']) == 617
    assert m['meta']['weights'] == s1['weights_sha'] and m['meta']['adapter'] == s1['config_sha']
    for item in m['rows'].values():
        assert sha(folder/item['file']) == item['sha']
    return sha(folder/'manifest.json')

def export(work, s1, manifest):
    src = work/'training/outputs_R3/epoch1'
    meta = read(src/'CHECKPOINT.json')
    assert meta['epoch'] == 1 and meta['step'] == 78 and not meta['partial']
    assert meta['arm'] == 'R3' and meta['parent'] == s1['weights_sha']
    assert meta['kd_manifest'] == manifest == sha(work/'kd/manifest.json')
    ev = work/'eval'
    dst = ev/'checkpoints/epoch1'
    transfer(src, dst/'stage2', meta)
    shutil.copyfile(src/'reader.pt', ev/'reader.pt')
    assert sha(ev/'reader.pt') == meta['reader_sha']
    meta['model'] = BASE + ':' + meta['weights_sha'] + ':' + meta['config_sha']
    write(dst/'STAGE2.json', meta)
    pins = dict(model=meta['model'],tokenizer=read(work/'inputs.json')['tokenizer'],
                parent=meta['parent'],reader_sha=meta['reader_sha'],kd_manifest=manifest)
    write(ev/'params.json', pins)
    write(work/'lineage.json',dict(inputs=read(work/'inputs.json'),s1=s1,e1=meta))
    return pins

def chain(work, launch):
    tr = work/'training'
    launch(tr/'stage1_payload','train_stage1_six.py')
    s1 = parent(tr)
    launch(tr,'fresh_kd.py','--prepare-kd',str(work/'kd'))
    manifest = targets(work,s1)
    launch(tr,'fresh_kd.py','--arm','R3','--kd-dir',str(work/'kd'))
    pins = export(work,s1,manifest)
    launch(work/'eval','evaluate.py')
    done = read(work/'eval/DONE.json')
    assert done['model'] == pins['model'] and done['public_sha'] == read(work/'inputs.json')['public']
    score(work)
    from aggregate import aggregate
    from collections import Counter
    rows = read(work/'scores.json')
    metrics = {}
    for method, available, native, semantic, false_inf in aggregate(rows):
        counts = Counter(r['case'] for r in rows if r['policy']==method
                         and r['phase']=='C' and r['status']=='OK')
        metrics[method] = dict(tcr=sum(v==10 for v in counts.values())/100,
                               available=available/1000, native=native/1000,
                               semantic=semantic/1000, false_infeasible=false_inf)
    write(work/'metrics.json',metrics)

def launch(folder, script, *args):
    cmd = [sys.executable]
    if script != 'evaluate.py':
        cmd += ['-m','torch.distributed.run','--standalone','--nproc_per_node=2']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1', HF_HUB_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')
    subprocess.run([*cmd,script,*args],cwd=folder,env=env,check=True)

if __name__ == '__main__':
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        raise RuntimeError('Assertions required')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('assets'))
    p.add_argument('--fc',type=Path,required=True)
    p.add_argument('--work',type=Path,default=Path('work'))
    p.add_argument('--check-only',type=Path,metavar='TOKENIZER_JSON')
    a = p.parse_args()
    tokenizer = a.check_only
    if tokenizer is None:
        if not Path('/kaggle/working').is_dir():
            p.error('Training requires Kaggle with two T4 GPUs')
        from huggingface_hub import snapshot_download
        tokenizer = Path(snapshot_download(REPO,revision=REV,
                         allow_patterns=['*.json','*.safetensors','*.txt','*.model']))/'tokenizer.json'
    setup(a.work.resolve(),a.assets,tokenizer,a.fc)
    if a.check_only is None:
        chain(a.work.resolve(),launch)
