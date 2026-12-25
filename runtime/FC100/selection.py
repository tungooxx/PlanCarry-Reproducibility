"""Precommitted validation-only decision; parent is an eligible candidate."""
from policy import trigger
def should_compact(schedule,active,suffix,cap,tail,budget):
    assert schedule in ('EAGER','BUDGET')
    return schedule=='EAGER' or trigger(active,suffix,cap,tail,budget)
def choose(rows):
    assert len(rows)==3 and [x['name'] for x in rows]==['parent','epoch1','epoch2']
    for r in rows:
        assert all(type(r[k]) is int and 0<=r[k]<=60 for k in ('budget','eager','recovery'))
    threshold=rows[0]['eager']-3
    eligible=[(i,r) for i,r in enumerate(rows) if r['eager']>=threshold]
    return max(eligible,key=lambda z:(z[1]['budget'],z[1]['eager'],z[1]['recovery'],-z[0]))[1]
