"""One offline build, reused by all steps and epochs."""
import json
from pathlib import Path
import torch
import transformers
from teacher_targets import generate,save_targets,load_targets,digest,layout

def metadata(model,base,weights,config,train,schedule):
    from transformers.utils.hub import cached_file
    repo,rev = base.split(':')[0].split('@')
    opts = dict(revision=rev,local_files_only=True)
    tok = transformers.AutoTokenizer.from_pretrained(repo,**opts)
    files = {f:digest(cached_file(repo,f,**opts)) for f in ('tokenizer.json','tokenizer_config.json','config.json')}
    if files['tokenizer.json']!='c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539':
        raise ValueError('unexpected Qwen tokenizer for native headers')
    code = {name:digest(Path(__file__).with_name(name)) for name in
            ('teacher_targets.py','memory_loss.py','segments.py','contract.py','checkpoint_layers.py','kd_store.py','persisted_train.py','train_s2.py')}
    return dict(version=1,base=base,weights=weights,adapter=config,train=train,schedule=schedule,
                files=files,code=code,special=sorted(set(tok.all_special_ids)|{151644,151645}),
                limit=model.config.max_position_embeddings,torch=str(torch.__version__),
                transformers=str(transformers.__version__),top=32,forward=.6,weight=.2)

def build_part(folder,rows,meta,model,rank,world):
    part = {}
    for i in range(rank,len(rows),world):
        row = rows[i]
        targets = generate(model,row,set(meta['special']),meta['limit'])
        path = folder/f'{i}.pt'
        checksum = save_targets(path,row,meta,targets)
        plan = layout(row,set(meta['special']))
        part[row['id']] = dict(file=path.name,sha=checksum,
            too_long=sum(row['assistant_spans'][j][1]>meta['limit'] for j in plan),
            segments=len(targets),tokens=sum(len(t['w']) for t in targets.values()),
            mass=sum(float(t['w'].sum()) for t in targets.values()))
    return part

def open_store(folder,rows,meta):
    path = folder/'manifest.json'
    stored = json.loads(path.read_text())
    if stored['meta']!=meta or set(stored['rows'])!={r['id'] for r in rows}:
        raise ValueError('KD cache source mismatch')
    entries = stored['rows']
    def get(row):
        item = entries[row['id']]
        return load_targets(folder/item['file'],row,meta,item['sha'])
    for row in rows:
        get(row)  # fail before any optimizer steps
    return get,dict(kd_manifest=digest(path),kd_weight=.2,kd_top=32,kd_forward=.6)
