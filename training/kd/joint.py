"""Both transport modes carry the same retained tensors and objective."""
from pathlib import Path
import hashlib,json
def handoff_plan(rows,epoch):
    assert epoch in (1,2)
    out={};offset=epoch-1
    for r in sorted(rows,key=lambda x:x['id']):
        n=len(r['boundaries']);assert n>=1 and r['id'] not in out
        out[r['id']]=['LIVE' if (offset+j)%2==0 else 'DISK' for j in range(n)]
        offset+=n
    return out
def take_live(mode,state):
    assert mode in ('LIVE','DISK')
    assert (state is not None)==(mode=='LIVE')
    return state
def validate_continuous(rows,cases):
    assert len(rows)==len(cases) and {r['case'] for r in rows}==set(cases)
    for r in rows:
        assert set(r['arms'])=={'EAGER'} and [q['depth'] for q in r['arms']['EAGER']]==list(range(1,11))
    return len(rows)*10
def verify_inputs(root):
    from segments import split_row,validate_rows
    from balanced import make_plan
    R=Path(root)
    hashes={'TRAIN_ENCODED.jsonl':'53ac408a40962dd17598ad929951b24a67ce77801832cb3cae20a19e6b0294e1','BALANCE_PLAN.json':'7fbd3ef4c1d2c737861afb147a70adeeafb0171daba6a665a1968945e092c326','PARENT_META.json':'71ceb7ad102bd901c0c6febc4b789ef832c9783bd08607ba14ada2ebc2eea898','G23_INPUTS.json':'34f8c04412985138df8ae25cb323b8227569c359b2b69da4dd844d8465a798c6','FRESH_INPUTS.json':'9eba9c8b3bc81e39da0e5eb6f81dbecb089c0d68a58e0a096e1e5ef6b305c8e2','RESET_TEST_INPUTS.json':'ac507552a85a90d27d6e81c7f3530aa2bb82d62a752f90ae91b06b9fe818a7a7'}
    for n,h in hashes.items():assert hashlib.sha256((R/n).read_bytes()).hexdigest()==h,n
    rows=[json.loads(x) for x in (R/'TRAIN_ENCODED.jsonl').read_text().splitlines()]
    assert validate_rows(rows,306)==1006 and len({r['case'] for r in rows})==206
    assert make_plan([split_row(r) for r in rows],39)==json.loads((R/'BALANCE_PLAN.json').read_text())
    # Same physical eager retention, with the continuous generation reserve.
    for r in rows:
        ss=split_row(r);pub=r['boundaries'][0][0]
        assert r['assistant_spans'][0][0]+257<=1024
        for j,s in enumerate(ss[:-1]):
            reserve=r['assistant_spans'][j+1][0]-s['end']+257
            assert pub+s['end']-s['retained_start']+reserve<=1024
        assert all(b-a<=257 for a,b in r['assistant_spans'])
    used={r['case'] for r in rows}
    for n,size in [('G23_INPUTS.json',16),('FRESH_INPUTS.json',8),('RESET_TEST_INPUTS.json',10)]:
        rs=json.loads((R/n).read_text());ids={r['case'] for r in rs}
        assert len(rs)==len(ids)==size and not used.intersection(ids)
        used.update(ids)
        assert sum(r['shard']==0 for r in rs)==sum(r['shard']==1 for r in rs)==size//2
        assert all(len(r['steps'])==10 and [s['depth'] for s in r['steps']]==list(range(1,11)) for r in rs)
    return dict(g23=160,fresh=80,matched=100,reset=100)
