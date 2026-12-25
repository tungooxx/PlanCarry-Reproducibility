"""Render the Reader E1 reference tables with Python 3.10+."""
import csv
from pathlib import Path

def rows(name):
    with (Path(__file__).parent / 'results' / name).open() as f:
        reader = csv.reader(f)
        next(reader)
        yield from reader

def balanced(fp, tp, n):
    if not (0 <= fp <= n and 0 <= tp <= n):
        raise ValueError('Invalid counts')
    return (n - fp + tp) / (2 * n)

def main():
    print('| Suite | Method | Available | Native | Semantic | False infeasible (count) |')
    print('|---|---|---:|---:|---:|---:|')
    for suite, method, *counts in rows('c10.csv'):
        ok, native, semantic, fi = map(int, counts)
        assert 0 <= max(native, semantic, fi) <= ok <= 1000
        print(f'| {suite} | {method} | {ok/1000:.1%} | {native/1000:.1%} | {semantic/1000:.1%} | {fi} |')
    print('\n| Method | False positives | True positives | Balanced accuracy |')
    print('|---|---:|---:|---:|')
    data = list(rows('d2.csv'))
    for m in dict.fromkeys(row[0] for row in data):
        group = [r for r in data if r[0] == m]
        assert sorted(r[1] for r in group) == ['0','1','2']
        fp, tp = [sum(int(r[i]) for r in group) for i in (2,3)]
        print(f'| {m} | {fp}/297 | {tp}/297 | {balanced(fp,tp,297):.2%} |')

if __name__ == '__main__':
    main()
