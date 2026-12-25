def span(event,offset,n,arm):
 end=offset+len(event['suffix'])-5
 assert arm in ('OBS','CONTROL') and 0<n<=128 and end-offset>=2*n+4
 if arm=='CONTROL':end-=n
 return [end-n,end]

def trim(spans):
 result=[];used=0
 for a,b in reversed(spans):
  if used+(b-a)>128:break
  result.insert(0,[a,b]);used+=b-a
 return result

def select(positions,public,anchor,end,spans,limit):
 assert positions[-1]==end-1 and positions[:public]==list(range(public))
 core=list(range(public))+list(range(anchor,end))
 assert set(core).issubset(positions)
 if len(core)>limit:return None,[]
 keep=set(core);chosen=[]
 for a,b in reversed(trim(spans)):
  extra=set(range(a,b))
  assert extra.issubset(positions)
  if len(keep|extra)>limit:break
  keep.update(extra);chosen.insert(0,[a,b])
 assert len(keep)<=limit and len(keep)-len(core)<=128
 return sorted(keep),chosen

