"""Causal state labels from already-observed native IPC execution receipts."""
import hashlib,re
H='Observed net changes from the native PDDL transition system:\n'
T='\nContinue toward the goal.'
PAT=re.compile(r'([a-zA-Z_][a-zA-Z0-9_-]*\([a-zA-Z0-9_, -]*\)): (true|false) -> (true|false)')
def update_facts(known,receipt):
    assert receipt.count(H)==1
    b=receipt.split(H,1)[1];assert T in b
    lines=b.split(T,1)[0].splitlines();assert lines
    out=dict(known);seen=set()
    for l in lines:
        m=PAT.fullmatch(l);assert m,l
        atom,old,new=m.groups();old=old=='true';new=new=='true'
        assert atom not in seen and old!=new
        assert atom not in out or out[atom]==old,(atom,out.get(atom),old)
        seen.add(atom);out[atom]=new
    return out
def select_facts(known,recent,key,limit=8):
    assert 0<limit<=8 and set(recent)<=set(known) and all(known[k]==v for k,v in recent.items())
    def order(k):return hashlib.sha256((key+'\0'+k).encode()).digest()
    a=sorted(recent,key=order);b=sorted(set(known)-set(recent),key=order)
    selected=a[:min(len(a),(limit+1)//2)]+b[:limit//2]
    rest=sorted(set(known)-set(selected),key=order)
    selected+=rest[:limit-len(selected)]
    return [(k,known[k]) for k in sorted(selected,key=order)]
def branch_row(start,probe):
    p=probe['prompt_ids'];a=probe['answer_ids']
    assert type(start) is int and 0<=start<=32768 and p and a
    end=start+len(p)+len(a)
    assert end<=32768
    r=dict(input_ids=[0]*start+p+a,position_ids=list(range(end)),labels=[-100]*(start+len(p))+a)
    return r,dict(start=start,end=end,targets=len(a),drop=None,hold=False)
