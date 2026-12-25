"""Allow the original audited cache or a fresh cache with exact current provenance."""
from pathlib import Path
import json
from teacher_targets import digest
import kd_store
PIN='a54ca1ef740da18a94c56e9d7b1dd93e2b001387511e30a861a936de335e9b5f'
def open_verified(folder,rows,current):
    path=folder/'manifest.json'
    meta=current
    if digest(path)==PIN:
        old=json.loads(path.read_text())['meta']
        if current.keys()!=old.keys() or any(current[k]!=old[k] for k in old if k!='code'):
            raise ValueError('teacher environment mismatch')
        for n,h in old['code'].items():
            if n not in ('persisted_train.py','train_s2.py','checkpoint_layers.py') and current['code'][n]!=h:
                raise ValueError('target code mismatch')
        meta=old
    fetch,info=kd_store.open_store(folder,rows,meta)
    info['original_v1_cache']=meta is not current
    return fetch,info
