from retention import select,trim
arms=['PLAN','REENCODE','BOUNDED']
sizes=[38]
def depths(ph):
 assert ph in (0,1,2,3)
 return list(range(1,11)) if ph==0 else [ph]
def kept(mode,positions,public,anchor,end,ss,limit):
 assert mode in ('PLAN','OBS','REENCODE')
 return select(positions,public,anchor,end,[],limit)
def cases_for(public,b,sh):
 assert b==0 and sh in (0,1)
 return [x for x,r in public.items() if r['batch']==b and r['shard']==sh]
