"""Pure contracts shared by the continuous actor and offline audit."""
from policy import ARMS,summary_positions
def select_ids(ids,positions,keep):
    if len(ids)!=len(positions) or positions!=sorted(set(positions)) or keep!=sorted(set(keep)):
        raise ValueError('invalid token/position map')
    index=dict(zip(positions,ids))
    if not keep or any(p not in index for p in keep):
        raise ValueError('retention references missing positions')
    return [index[p] for p in keep]
def append_positions(positions,end,n):
    if positions!=sorted(set(positions)) or not positions or end!=positions[-1]+1 or n<0:
        raise ValueError('invalid logical append')
    return positions+list(range(end,end+n)),end+n
def absorbing(depth,reason):
    return dict(depth=depth,status='ABSORBING_FAILURE',reason=reason,output=None)
def summary_replacement(ids,positions,public,end,replacement,available):
    if len(ids)!=len(positions) or positions[:public]!=list(range(public)) or end!=positions[-1]+1:
        raise ValueError('invalid public summary prefix')
    return ids[:public]+replacement,summary_positions(public,end,len(replacement),available)
def validate_public(rows):
    assert len(rows)==16 and len({r['case'] for r in rows})==16
    assert sum(r['shard']==0 for r in rows)==sum(r['shard']==1 for r in rows)==8
    for r in rows:
        assert set(r)=={'case','source','prior_observation','steps','shard'}
        assert len(r['steps'])==10
        for d,s in enumerate(r['steps'],1):
            assert set(s)=={'depth','field','delta','observation'} and s['depth']==d
            assert s['field'] in ('opening','closing','travel','duration') and type(s['delta']) is int and s['delta']!=0
def completed(g):
    return bool(g and g['terminated'] and g['text'].strip())
