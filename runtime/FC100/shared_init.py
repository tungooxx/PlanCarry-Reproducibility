"""Single actual P0/P1 writer trajectory. No compaction until P1 commits."""
import time
from direct_runtime import advance
from r3_contract import CAP,BUDGET,fits,next_anchor
import budget_continuous as bc

def initialize(m,t,r):
 s,ids,g,seconds=bc.init(m,t,r)
 p0=dict(depth=0,status='OK' if s is not None else 'GENERATION_INCOMPLETE',output=g,seconds=seconds)
 if s is None:
  p0['reason']=g['stop_reason']
  return None,None,None,p0,dict(depth=1,status='ABSORBING_FAILURE',reason='p0_generation_incomplete',output=None)
 assert s.positions==list(range(s.next_pos)) and len(ids)==s.next_pos
 p0.update(active=len(ids),logical_end=s.next_pos,anchor=r['drop_end'])
 suffix=r['event0']['suffix'];tail=r['newline'];assert fits(len(ids),len(suffix),len(tail))
 assert suffix[-len(r['assistant_header']):]==r['assistant_header']
 anchor0=r['drop_end'];start=s.next_pos+len(suffix)-len(r['assistant_header'])
 before=s.next_pos
 bc.sync();ts=time.monotonic();s,l=advance(m,s,suffix,last_only=True);s,g=bc.decode(m,t,s,l,CAP);bc.sync()
 p1=dict(depth=1,status='OK',output=g,seconds=time.monotonic()-ts,field='opening',delta=15,active_before=before,full_context=True,anchor_before=anchor0)
 if not bc.completed(g):
  p1.update(status='GENERATION_INCOMPLETE',reason=g['stop_reason'])
  return None,None,None,p0,p1
 s,_=advance(m,s,tail,last_only=True);ids=ids+suffix+g['ids']+tail
 assert s.positions==list(range(s.next_pos)) and len(ids)==s.next_pos<=BUDGET
 anchor=next_anchor(anchor0,start,g['text']);assert r['public_end']<=anchor<s.next_pos
 p1.update(active=len(ids),logical_end=s.next_pos,anchor_after=anchor,hold=(anchor==anchor0))
 return s,ids,anchor,p0,p1
