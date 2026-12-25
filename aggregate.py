"""Aggregate one scored C10 JSON array per shard, including blocked steps."""
import json
from collections import defaultdict
from pathlib import Path

def aggregate(rows, cases=100):
    groups = defaultdict(dict)
    for x in rows:
        if x['phase'] != 'C':
            continue
        group = groups[x['policy']]
        key = (x['case'], x['j'])
        if key in group or key[1] not in range(1,11):
            raise ValueError(key)
        flags = [x[k] for k in ('native','semantic','false_infeasible')]
        if any(v not in (0,1) for v in flags):
            raise ValueError(key)
        ok = x['status'] == 'OK'
        if not ok and any(flags):
            raise ValueError(key)
        group[key] = (ok, *flags)
    if not groups:
        raise ValueError('Missing continuous results')
    keys = set(next(iter(groups.values())))
    if len(keys) != cases*10 or len({c for c,j in keys}) != cases:
        raise ValueError('Incomplete cohort')
    for name, group in groups.items():
        if set(group) != keys:
            raise ValueError('Unpaired policies')
        yield name, *map(sum, zip(*group.values()))

if __name__ == '__main__':
    import sys
    for row in aggregate(x for f in sys.argv[1:] for x in json.loads(Path(f).read_text())):
        print(*row, sep=',')
