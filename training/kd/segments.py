"""Teacher-forced segments with the exact inference retention policy."""
def normalize_g0(r):
    assert r['split']=='train'
    s=r['spans']
    return dict(id=r['id'],case=r['case'],kind='replay',input_ids=r['input_ids'],position_ids=r['position_ids'],labels=r['labels'],boundaries=[[s['drop'][0],s['drop'][1],s['mask_from']]],assistant_spans=[s['prior_body'],s['target_body']],holds=[False])
def split_row(r):
    ids=r['input_ids'];n=len(ids);bs=r['boundaries'];spans=r['assistant_spans'];labels=r['labels']
    holds=r.get('holds',[False]*len(bs))
    assert 0<n<=32768 and r['position_ids']==list(range(n)) and len(labels)==n
    assert 1<=len(bs)<=10 and len(spans)==len(bs)+1 and len(holds)==len(bs)
    assert all(type(h) is bool for h in holds) and not holds[0]
    assert all(0<lo<hi<=n for lo,hi in spans) and spans[-1][1]==n
    assert all(spans[i][1]<spans[i+1][0] for i in range(len(spans)-1))
    assert labels==[v if any(lo<=i<hi for lo,hi in spans) else -100 for i,v in enumerate(ids)]
    start=0;retained_start=bs[0][0];out=[]
    for j,(lo,hi,end) in enumerate(bs):
        assert 0<=lo<hi<spans[j][0]<end==spans[j][1]<n
        assert lo==bs[0][0] and (j==0 or start<hi)
        assert start<spans[j][0] and labels[start]==-100
        drop=None if holds[j] else [retained_start,hi]
        assert drop is None or drop[0]<drop[1]
        if drop is not None:retained_start=hi
        out.append(dict(start=start,end=end,drop=drop,targets=sum(x!=-100 for x in labels[start:end]),kind='prior' if j==0 else ('recovery' if holds[j-1] else 'revision'),hold=holds[j],depth=j,retained_start=retained_start))
        start=end
    assert labels[start]==-100 and start<spans[-1][0]<n
    out.append(dict(start=start,end=n,drop=None,targets=sum(x!=-100 for x in labels[start:n]),kind='recovery' if holds[-1] else 'revision',hold=False,depth=len(bs),retained_start=retained_start))
    assert all(x['targets']>0 for x in out)
    assert sum(x['targets'] for x in out)==sum(x!=-100 for x in labels)
    return out
def validate_rows(rows,n):
    assert len(rows)==n and len({r['id'] for r in rows})==n
    return sum(len(split_row(r))-1 for r in rows)
