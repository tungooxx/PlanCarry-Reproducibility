"""Offline descriptive summaries from R3 training logs; no decision gate."""
import collections,json,sys,math
from pathlib import Path

def summarize(rows):
    groups={}
    for r in rows:
        for key in [('epoch_status',r['epoch'],r.get('teacher_exact','unknown')),
                    ('epoch_domain',r['epoch'],r.get('source')),
                    ('epoch_family',r['epoch'],r['family']),
                    ('epoch_depth_status',r['epoch'],r['depth'],r.get('teacher_exact','unknown')),
                    ('epoch_domain_status',r['epoch'],r.get('source'),r.get('teacher_exact','unknown'))]:
            g=groups.setdefault(key,dict(segments=0,tokens=0,weight=0.,kd_objective=0.,ce_sum=0.,response_tokens=0,selected_ce_sum=0.,selected_ce_tokens=0,cos_sum=0.,cos_n=0,cos_negative=0,kd_norm_sum=0.,local_ce_norm_sum=0.,local_ce_norm_n=0,ids=set()))
            g['segments']+=1;g['ids'].add(r['row_id'])
            g['tokens']+=r['kd_tokens'];g['weight']+=r['kd_mass'];g['kd_objective']+=r['kd_objective']
            g['ce_sum']+=r['sum_ce'];g['response_tokens']+=r['tokens']
            if 'selected_ce' in r:
                g['selected_ce_sum']+=r['selected_ce']*r['kd_tokens'];g['selected_ce_tokens']+=r['kd_tokens']
            c=r.get('kd_ce_cosine')
            if c is not None and math.isfinite(c):
                g['cos_sum']+=c;g['cos_n']+=1;g['cos_negative']+=int(c<0)
            scale=r['amp_scale']
            g['kd_norm_sum']+=r['reader_kd_scaled_norm']/scale
            if 'local_ce_scaled_norm' in r:
                g['local_ce_norm_sum']+=r['local_ce_scaled_norm']/scale;g['local_ce_norm_n']+=1
    result=[]
    for k,g in groups.items():
        ids=g.pop('ids')
        g.update(group=list(k),distinct_rows=len(ids),
            mean_cosine=g['cos_sum']/g['cos_n'] if g['cos_n'] else None,
            selected_ce=g['selected_ce_sum']/g['selected_ce_tokens'] if g['selected_ce_tokens'] else None,
            response_ce=g['ce_sum']/g['response_tokens'] if g['response_tokens'] else None)
        result.append(g)
    return result
if __name__=='__main__':
    path=Path(sys.argv[1])
    result=summarize(json.loads(l) for l in path.read_text().splitlines() if l.strip())
    path.with_name('KD_DIAGNOSTICS_SUMMARY.json').write_text(json.dumps(result,indent=2))
