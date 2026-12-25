"""Budget is physical cache positions, never absolute RoPE position."""
from infeasible import is_infeasible
ARMS=('FULL','SLIDING','SUMMARY','TEXT_PLAN','PLAN_KV')
BUDGET=1024
CAP=256
SUMMARY_CAP=160
class BudgetFailure(RuntimeError):pass
def trigger(active,suffix,cap,tail,budget=BUDGET):
    assert all(type(x) is int and x>=0 for x in (active,suffix,cap,tail,budget))
    return active+suffix+cap+tail>budget
def retain(arm,positions,public,anchor,available):
    if positions!=sorted(set(positions)) or positions[:public]!=list(range(public)) or not 0<public<len(positions):
        raise ValueError('invalid active/public positions')
    if available<public+1:raise BudgetFailure('public prefix leaves no memory capacity')
    if arm in ('PLAN_KV','TEXT_PLAN'):
        if anchor not in positions or anchor<public:raise BudgetFailure('missing model-written anchor')
        keep=positions[:public]+[p for p in positions[public:] if p>=anchor]
        if len(keep)>available:raise BudgetFailure('infeasible-hold/plan block exceeds available budget')
    elif arm=='SLIDING':
        keep=positions[:public]+positions[max(public,len(positions)-(available-public)):]
    else:raise ValueError(arm)
    if len(keep)>available or len(keep)>=len(positions):raise BudgetFailure('no fitting reduction')
    return keep
def update_anchor(old,new,text):
    return old if is_infeasible(text) else new
def summary_positions(public,end,n,available):
    if n<=0 or public+n>available or end-n<public:raise BudgetFailure('summary does not fit')
    return list(range(public))+list(range(end-n,end))

def schedule_request(arm,active,suffix,cap,tail,budget=BUDGET):
    if arm not in ARMS:raise ValueError(arm)
    return arm=='PLAN_KV' or (arm!='FULL' and trigger(active,suffix,cap,tail,budget))

def retain_every_revision(positions,public,anchor,available):
    # A hold can already begin at the earliest retained private position.
    # Do not silently evict that prior plan just to force a deletion.
    if positions!=sorted(set(positions)) or positions[:public]!=list(range(public)) or not 0<public<len(positions):
        raise ValueError('invalid active/public positions')
    if available<public+1:raise BudgetFailure('public prefix leaves no memory capacity')
    if anchor not in positions or anchor<public:raise BudgetFailure('missing model-written anchor')
    keep=positions[:public]+[p for p in positions[public:] if p>=anchor]
    if len(keep)>available:raise BudgetFailure('infeasible-hold/plan block exceeds available budget')
    return keep
