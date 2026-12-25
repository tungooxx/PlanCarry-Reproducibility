"""Frozen NaturalPlan semantic scorer, separate 10-revision BUDGET and 3-reset horizons."""
import json,sys,statistics
from pathlib import Path
from score_semantic import semantic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"overlay"))
from infeasible import normalize_infeasible
R=Path(__file__).resolve().parent
ARMS={'continue_budget':10,'hard_reset_compact':3}
def fmt(v):
 assert 0<=v<1440
 return f'{(v//60)%12 or 12}:{v%60:02d}'+('AM' if v<720 else 'PM')
def task(f):return dict(constraints=[[f['place'],fmt(f['depart'])],[f['friend'],f['loc'],fmt(f['opening'])+' to '+fmt(f['closing']),f['duration']]],dist_matrix={f['place']:{f['loc']:f['travel']}})
def valid(z,f):
 g=z.get('output');return int(bool(z.get('status')=='OK' and g and g.get('terminated') and semantic(normalize_infeasible(g['text']),task(f),0)['semantic_success']))
def score_case(r,o):
 assert r['case']==o['case'] and r['cohort']==o['cohort']
 z=dict(case=r['case'],cohort=r['cohort'],p0=valid(r['p0'],o['p0_facts']),p1=valid(r['p1'],o['p1_facts']))
 for a,n in ARMS.items():
  assert [v['depth'] for v in r[a]]==list(range(1,n+1))
  z[a]=[valid(v,s['facts']) for v,s in zip(r[a],o['steps'][:n])]
 return z
def aggregate(rows):
 n=len(rows);assert n>0 and len({r['case'] for r in rows})==n
 z=dict(cases=n,p0_correct=sum(r['p0'] for r in rows),p1_correct=sum(r['p1'] for r in rows),p1_given_p0_correct=sum(r['p0'] and r['p1'] for r in rows),p1_given_p0_n=sum(r['p0'] for r in rows),p1_recovery_correct=sum(not r['p0'] and r['p1'] for r in rows),p1_recovery_n=sum(not r['p0'] for r in rows))
 for a,h in ARMS.items():
  z[a]=dict(correct=sum(sum(r[a]) for r in rows),n=n*h,per_depth=[sum(r[a][i] for r in rows) for i in range(h)],per_depth_n=n,all_revisions_correct=sum(all(r[a]) for r in rows),all_episode_correct=sum(r['p0'] and r['p1'] and all(r[a]) for r in rows),conditional_p1_correct=sum(sum(r[a]) for r in rows if r['p1']),conditional_p1_n=h*sum(r['p1'] for r in rows),conditional_p0_correct=sum(sum(r[a]) for r in rows if r['p0']),conditional_p0_n=h*sum(r['p0'] for r in rows))
  pairs=[(prev,cur) for r in rows for prev,cur in zip([r['p1']]+r[a][:-1],r[a])]
  z[a].update(previous_correct_success=sum(p and c for p,c in pairs),previous_correct_n=sum(p for p,c in pairs),previous_wrong_success=sum((not p) and c for p,c in pairs),previous_wrong_n=sum(not p for p,c in pairs))
 return z
def score(root,oracle):
 o={r['case']:r for r in oracle};assert len(o)==24;out={}
 for name in ('epoch6','epoch3'):
  rr=json.loads((Path(root)/'outputs'/name/'RESULTS.json').read_text());assert len(rr)==24 and {r['case'] for r in rr}==set(o)
  rows=[score_case(r,o[r['case']]) for r in rr];z={'aggregate':aggregate(rows),'cohorts':{c:aggregate([r for r in rows if r['cohort']==c]) for c in ('G23','FRESH')},'details':rows}
  for r in rr:
   assert len(r['states'])==4 and len(r['restore_receipts'])==3 and len(set(r['pids']))==len(set(r['nonces']))==4
   for d,rec in enumerate(r['restore_receipts']):
    prev=r['states'][d];assert rec['restored']==(prev['status']=='OK')
    if rec['restored']:assert rec['input_bank_sha']==prev['sha'] and rec['input_bank_bytes']==prev['bytes']
  z['reset_transport']={'actual_restores':sum(x['restored'] for r in rr for x in r['restore_receipts']),'opportunities':72,'complete_three_restore_chains':sum(all(x['restored'] for x in r['restore_receipts']) for r in rr)}
  revs=[v for r in rr for v in r['continue_budget']];attempts=[v for v in revs if v.get('compaction_triggered')];assert all(v['budget_would_trigger']==v['compaction_triggered'] for v in revs if 'budget_would_trigger' in v)
  z['budget_transport']={'requested_compactions':len(attempts),'physical_drops':sum((v.get('compaction') or {}).get('removed_positions',0)>0 for v in revs),'first_drop_by_case':{r['case']:next((v['depth'] for v in r['continue_budget'] if (v.get('compaction') or {}).get('removed_positions',0)>0),None) for r in rr},'budget_failures':sum(v['status']=='BUDGET_OR_SUMMARY_FAILURE' for v in revs)}
  out[name]=z
 return out
if __name__=='__main__':
 z=score(Path(sys.argv[1]),json.loads((R/'ORACLE_R3_LOCAL_ONLY.json').read_text()));Path(sys.argv[2]).write_text(json.dumps(z,indent=2));print(json.dumps({k:{n:x for n,x in v.items() if n!='details'} for k,v in z.items()}),flush=True)
