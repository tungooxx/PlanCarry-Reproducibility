"""Check the complete Reader E1 audit matrix before rendering tables."""
from collections import defaultdict
from report import rows

def verify():
    trajectories = defaultdict(dict)
    for suite, case, method, *bits in rows('trajectories.csv'):
        group = trajectories[suite, method]
        assert case not in group and len(bits) == 4
        assert all(len(s) == 10 and set(s) <= set('01') for s in bits)
        assert all(ok == '1' or n == s == i == '0' for ok,n,s,i in zip(*bits))
        group[case] = bits
    reference = {(s,m): list(map(int, counts)) for s,m,*counts in rows('c10.csv')}
    assert trajectories.keys() == reference.keys() and len(reference) == 8
    cases = set(next(iter(trajectories.values())))
    assert len(cases) == 100
    for key, group in trajectories.items():
        assert set(group) == cases
        counts = [sum(s.count('1') for s in col) for col in zip(*group.values())]
        assert counts == reference[key], (key, counts, reference[key])
    pairs = defaultdict(dict)
    for case, method, wording, f, t in rows('paired.csv'):
        group = pairs[method, wording]
        assert case in cases and case not in group and {f,t} <= {'0','1'}
        group[case] = int(f), int(t)
    subset = set(next(iter(pairs.values())))
    targets = {(m,w):(int(a),int(b)) for m,w,a,b in rows('d2.csv')}
    assert len(subset) == 99 and len(targets) == 12 and targets.keys() == pairs.keys()
    for key, group in pairs.items():
        assert set(group) == subset
        assert tuple(map(sum,zip(*group.values()))) == targets[key], key
    print('Verified 8,000 scheduled steps and 1,188 paired decisions')
    for key, group in trajectories.items():
        print(*key, 'completed trajectories / 100', sum(a[0]=='1'*10 for a in group.values()))

if __name__ == '__main__':
    verify()
