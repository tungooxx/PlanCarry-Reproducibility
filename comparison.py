"""Regenerate the matched checkpoint and baseline tables from scored flags."""
from collections import defaultdict
from random import Random
from report import rows

def load():
    groups = defaultdict(dict)
    subset = {r[1] for r in rows('base_matched.csv')}
    assert len(subset)==24
    for source in ('fc100.csv','supplement.csv'):
        for arm,phase,method,case,*flags in rows(source):
            if source=='fc100.csv':
                arm={'Reader':'Read','Writer':'W','Joint':'Joint'}[arm]+'_E1'
            group=groups[arm,phase,method]
            assert case not in group and len(flags)==4
            assert all(set(b)<={'0','1'} and len(b)=={'C':10,'R':3}[phase] for b in flags)
            assert all(ok=='1' or n==s==i=='0' for ok,n,s,i in zip(*flags))
            group[case]=flags
    full=set(map(str,range(100)))
    for (arm,_,_),group in groups.items():
        assert set(group)==(full if arm in ('Read_E1','W_E1','Joint_E1') else subset)
    return groups,subset

def stats(group,ids):
    bits=[group[c] for c in ids]
    total=sum(len(b[0]) for b in bits)
    completed=sum('0' not in b[0] for b in bits)
    return (completed,total,*(sum(x.count('1') for x in col) for col in zip(*bits)))

def tables():
    g,subset=load()
    ids=sorted(g['Read_E1','C','PLAN'],key=int)
    yield '## FC100 · Reader E1 references — 100 scenarios · 1,000 steps per row'
    yield ''
    yield '| Method | Context policy | TCR | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |'
    yield '|---|---|---:|---:|---:|---:|---:|'
    for method,label,budget in [('PLAN','PlanCarry (contextual K/V)','1,024'),('REENCODE','PlanCarry (Reencode)','1,024'),('BOUNDED','Bounded PiP','1,024'),('SELF_SUMMARY','Self-Summary','1,024 active'),('FULL','Full History','Uncapped by 1,024'),('PIP_ORIGINAL','PiP Original','Uncapped by 1,024')]:
        t,n,ok,nat,sem,inf=stats(g['Read_E1','C',method],ids)
        yield f'| {label} | {budget} | {t}% | {ok}/{n} | {nat/n:.1%} | {sem/n:.1%} | {inf} |'
    yield ''
    yield 'All rows share initial plans and observations. Full History passed 73 more Native checks than contextual K/V. Contextual K/V passed six more Semantic checks. Aggregating Semantic passes by scenario gives 16 wins, 16 losses and 68 ties for contextual K/V against Full History.'
    yield ''
    yield 'Self-Summary stopped in 97 scenarios because summary generation did not finish. Its 1,024-token limit applies to the active planning context. The summary writer uses a separate generation pass. Blocked updates remain in the denominator.'
    yield ''
    yield '### Paired Semantic accuracy differences · Reader E1'
    yield ''
    yield 'Differences are contextual K/V minus each reference in percentage points. The exploratory 95% percentile intervals resample 100 entire scenarios with replacement 10,000 times. The three comparisons are unadjusted.'
    yield ''
    yield '| Reference | Difference (pp) | 95% interval (pp) |'
    yield '|---|---:|---:|'
    for m,label in [('FULL','Full History'),('PIP_ORIGINAL','PiP Original'),('SELF_SUMMARY','Self-Summary')]:
        diff=[g['Read_E1','C','PLAN'][c][2].count('1')-g['Read_E1','C',m][c][2].count('1') for c in ids]
        rng=Random(1226)
        samples=sorted(sum(rng.choices(diff,k=100))/10 for _ in range(10000))
        yield f'| {label} | {sum(diff)/10:+.1f} | [{samples[250]:+.1f}, {samples[9749]:+.1f}] |'
    yield ''
    yield '## Checkpoint comparison · 24 shared scenarios · 240 C10 and 72 R3 steps per row'
    yield ''
    yield 'Each checkpoint uses the same 24 tasks from FC100. C10 measures ten continuous revisions. R3 measures three revisions with process restarts. TCR columns give completed trajectories out of 24. All accuracy columns include blocked steps. This subset was used during development.'
    yield ''
    yield '| Backbone | Checkpoint | C10 TCR | C10 Native | C10 Semantic | R3 TCR | R3 Native | R3 Semantic |'
    yield '|---|---|---:|---:|---:|---:|---:|---:|'
    arms=[('S1_E6','S1')]+[(a+'_E'+str(i),label+' E'+str(i)) for a,label in [('Read','Reader'),('W','Writer'),('Joint','Joint')] for i in (1,2,3)]+[('LRead','Reader E1'),('LW','Writer E1'),('LJoint','Joint E1')]
    def metrics(a,m):
        values=[]
        for ph in 'CR':
            t,n,ok,nat,sem,inf=stats(g[a,ph,m],subset)
            values.extend([f'{t}/24',f'{nat/n:.1%}',f'{sem/n:.1%}'])
        return ' | '.join(values)
    for a,label in arms:
        model='Llama 3.1 8B' if a.startswith('L') else 'Qwen2.5 7B'
        yield f'| {model} | {label} | {metrics(a,"PLAN")} |'
    yield ''
    yield 'The table above uses contextual K/V. Qwen Reader E1 and E3 each passed 40 of 240 C10 Semantic checks. Reader E1 completed 24 trajectories versus 19 for E3. Llama Reader E1 passed 27 checks versus 14 each for Writer and Joint.'
    yield ''
    yield '<details><summary>Matched Reencode and Bounded PiP results on the same 24 scenarios</summary>'
    yield ''
    yield '| Backbone | Checkpoint | Method | C10 TCR | C10 Native | C10 Semantic | R3 TCR | R3 Native | R3 Semantic |'
    yield '|---|---|---|---:|---:|---:|---:|---:|---:|'
    for a,label in arms:
        model='Llama 3.1 8B' if a.startswith('L') else 'Qwen2.5 7B'
        for m,name in [('REENCODE','Reencode'),('BOUNDED','Bounded PiP')]:
            if m=='BOUNDED' and a.startswith('L'):
                continue
            yield f'| {model} | {label} | {name} | {metrics(a,m)} |'
    yield ''
    yield 'Llama runs evaluated contextual K/V and Reencode only.'
    yield ''
    yield '</details>'

if __name__=='__main__':
    print('\n'.join(tables()))
