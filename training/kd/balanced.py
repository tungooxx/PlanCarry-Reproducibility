"""Fixed epoch-level group mass; no oversampling or per-row renormalization."""
import collections,math,random
MASS={'prior':.20,'first':.20,'mid':.30,'late':.30}
def group(d):
    assert type(d) is int and 0<=d<=10
    return 'prior' if d==0 else 'first' if d==1 else 'mid' if d<=5 else 'late'
def make_plan(all_segments,steps):
    assert type(steps) is int and steps>0
    counts=collections.Counter(group(s['depth']) for ss in all_segments for s in ss)
    assert set(counts)==set(MASS) and all(n>0 for n in counts.values())
    assert all(s['targets']>0 for ss in all_segments for s in ss)
    coef={k:steps*MASS[k]/counts[k] for k in MASS}
    assert abs(sum(coef[k]*counts[k]/steps for k in MASS)-1)<1e-12
    return dict(steps=steps,counts=dict(counts),mass=dict(MASS),coefficients=coef)
def coefficients(segments,plan):
    return [plan['coefficients'][group(s['depth'])] for s in segments]
def batches(horizons,seed):
    """Use each row once; distribute long horizons before shorter rows."""
    assert collections.Counter(horizons)=={1:166,2:20,4:40,6:40,10:40}
    rng=random.Random(seed);n=39
    buckets={h:[i for i,v in enumerate(horizons) if v==h] for h in (1,2,4,6,10)}
    for q in buckets.values():rng.shuffle(q)
    order=list(range(n));rng.shuffle(order);sizes=[7 if i in set(order[:6]) else 8 for i in range(n)]
    out=[[] for _ in range(n)]
    for h in (4,6,10):
        for q in out:q.append(buckets[h].pop())
    extra=rng.sample(range(n),3)
    for h,i in zip((4,6,10),extra):out[i].append(buckets[h].pop())
    for i in rng.sample(range(n),20):out[i].append(buckets[2].pop())
    for i,q in enumerate(out):
        while len(q)<sizes[i]:q.append(buckets[1].pop())
        rng.shuffle(q)
    rng.shuffle(out)
    assert all(not b for b in buckets.values())
    assert sorted(i for q in out for i in q)==list(range(len(horizons)))
    assert all(len(q) in (7,8) and {4,6,10}<=set(horizons[i] for i in q) for q in out)
    return out
def segment_term(sum_ce,targets,coefficient):
    assert type(targets) is int and targets>0 and math.isfinite(coefficient) and coefficient>=0
    return (sum_ce/targets)*coefficient
