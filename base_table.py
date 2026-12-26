"""Render the matched frozen-backbone comparison for C10."""
from collections import defaultdict
from report import rows

def table():
    data = defaultdict(dict)
    for label, case, step, *flags in rows('base_matched.csv'):
        key = case, int(step)
        assert key not in data[label] and len(flags)==4 and set(flags)<={'0','1'}
        assert flags[0]=='1' or flags[1:]==['0']*3
        data[label][key] = tuple(map(int,flags))
    labels = ['Base','Reader E1','Writer E1','Joint E1']
    assert set(data)==set(labels)
    cases = {c for c,j in data['Base']}
    expected = {(c,j) for c in cases for j in range(1,11)}
    assert len(cases)==24 and all(set(g)==expected for g in data.values())
    reference = {(a+' E1',c):bits for a,p,m,c,*bits in rows('fc100.csv')
                 if p=='C' and m=='PLAN'}
    for label in labels[1:]:
        for (c,j), flags in data[label].items():
            assert flags==tuple(int(b[j-1]) for b in reference[label,c])
    yield '| Checkpoint | TCR | Available steps | Native accuracy | Semantic accuracy | False INFEASIBLE |'
    yield '|---|---:|---:|---:|---:|---:|'
    for label in labels:
        g=data[label]
        complete=sum(all(g[c,j][0] for j in range(1,11)) for c in cases)
        ok,native,semantic,fi=map(sum,zip(*g.values()))
        yield f'| {label} | {complete}/24 ({complete/24:.1%}) | {ok}/240 | {native/240:.1%} | {semantic/240:.1%} | {fi} |'

if __name__=='__main__':
    print("## Base vs. PlanCarry · Matched C10 comparison — 24 shared scenarios · 240 steps per row\n")
    print('\n'.join(table()))
