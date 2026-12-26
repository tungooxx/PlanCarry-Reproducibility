"""Render the unified FC100 evaluation from scenario-level flags."""
from collections import defaultdict
from report import rows, balanced

def tables():
    groups = defaultdict(dict)
    for arm, phase, method, case, *bits in rows('fc100.csv'):
        bucket = groups[arm,phase,method]
        assert case not in bucket and len(bits)==4
        assert all(len(b)=={'C':10,'R':3}[phase] and set(b)<={'0','1'} for b in bits)
        assert all(a=='1' or n==s==f=='0' for a,n,s,f in zip(*bits))
        bucket[case]=bits
    assert len(groups)==18
    methods={'PLAN':'Contextual K/V','REENCODE':'Reencode','BOUNDED':'Bounded PiP'}
    labels={'KV':'PLAN','Reencode':'REENCODE','PiP':'BOUNDED'}
    for suite,case,method,*bits in rows('trajectories.csv'):
        if suite=='FC100' and method in labels:
            assert groups['Reader','C',labels[method]][case]==bits
    for phase,n in [('C',10),('R',3)]:
        if phase=='C':
            yield '## FC100 · Continuous revision (C10)'
            yield ''
            yield 'Each method receives ten updates per scenario under a 1,024-token budget. Trajectory completion rate (TCR) counts scenarios with an output at every update. Availability and both accuracy measures use all 1,000 scheduled steps, including blocked steps. All targets are feasible.'
        else:
            yield '## FC100 · Recovery (R3)'
            yield ''
            yield 'Each update resumes from saved state in a fresh process. TCR requires outputs at all three updates. Step metrics use all 300 scheduled updates per row.'
        yield ''
        yield '| Checkpoint | Method | TCR | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |'
        yield '|---|---|---:|---:|---:|---:|---:|'
        for arm in ['Reader','Writer','Joint']:
            for method,label in methods.items():
                group=groups[arm,phase,method]
                assert set(group)==set(map(str,range(100)))
                tcr=sum(b[0]=='1'*n for b in group.values())
                ok,native,semantic,fi=[sum(x.count('1') for x in col) for col in zip(*group.values())]
                yield f'| {arm} E1 | {label} | {tcr}% | {ok/(100*n):.1%} | {native/(100*n):.1%} | {semantic/(100*n):.1%} | {fi} |'
        yield ''
        if phase=='C':
            yield 'Reader E1 completed 99 trajectories with contextual K/V and 90 with the Reencode ablation. Reencode passed 32 more Native checks and two more Semantic checks. Completion measures continuity independently of plan validity.'
            yield ''
    yield '## Reader E1 · Matched D2 feasibility'
    yield ''
    yield 'Each of 99 histories has a feasible and an infeasible variant under three wordings. A positive prediction means INFEASIBLE. Equal rates for contextual K/V give 50% balanced accuracy, so high completion alone does not establish prompt robustness.'
    yield ''
    yield '| Method | False positives | True positives | Balanced accuracy |'
    yield '|---|---:|---:|---:|'
    for m,code in labels.items():
        data=[r for r in rows('d2.csv') if r[0]==m]
        assert len(data)==3
        fp,tp=[sum(int(r[i]) for r in data) for i in (2,3)]
        yield f'| {methods[code]} | {fp}/297 | {tp}/297 | {balanced(fp,tp,297):.2%} |'

if __name__=='__main__':
    print('\n'.join(tables()))
