"""CPU-only contract check. Does not load teacher, weights or evaluation cases."""
from pathlib import Path
from contract import read_rows, sha
from teacher_targets import layout, content
import sys
p=Path(sys.argv[1])/'TRAIN_ENCODED.jsonl'
assert sha(p)=='1223a2522fcc5bc2de5f5ffde6c233df1a2315c5c6c491f5d7a864a12e778312'
rows=read_rows(p)
assert len(rows)==617
n=usable=ambiguous=eligible=0
for row in rows:
    plan=layout(row,{151643,151644,151645})
    n+=len(row['boundaries'])
    ambiguous+=sum(not content(row,j,set()) for j in range(len(row['assistant_spans'])))
    for j,t in plan.items():
        assert j>0 and set(t['body'])<=set(t['positions'])
        assert len(t['positions'])<row['assistant_spans'][j-1][1]
        usable+=bool(t['eligible'])
        eligible+=len(t['eligible'])
assert n==2810
print(dict(train=len(rows),boundaries=n,usable_before_teacher=usable,
           excluded_spans=ambiguous,candidate_tokens=eligible))
