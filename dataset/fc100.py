"""Construct FC100 from the original NaturalPlan tasks and pre-repair updates."""
import hashlib
import json
from pathlib import Path

SOURCE = Path(__file__).with_name('source.json')
SOURCE_SHA = '68401d989aeb8a4d287fc3fb12930d857a04fa869c5d6b111c32e217e3b492b9'
PUBLIC_SHA = '3ea7ce79524eac3a0184cfe83f41f55d44abb04e8dc9156387e6d4c14c31182a'
ORACLE_SHA = '2188d0af39f2fc6e436dddd9241160839ef08167f4ae92ff32f9909433bdd09f'

def feasible(f):
    arrival = f['depart'] + f['travel']
    return (f['duration'] > 0 and f['travel'] >= 1 and
            0 <= f['opening'] < f['closing'] < 1440 and
            max(arrival, f['opening']) + f['duration'] <= f['closing'])

def clock(n):
    return f'{n//60%12 or 12}:{n%60:02d}' + ('AM' if n < 720 else 'PM')

def solution(f):
    assert feasible(f)
    a = f['depart'] + f['travel']
    s = max(a, f['opening'])
    d = f['duration']
    wait = f" You wait until {clock(s)}." if s > a else ""
    return (f"SOLUTION:You start at {f['place']} at {clock(f['depart'])}. "
            f"You travel to {f['loc']} in {f['travel']} minutes and arrive at {clock(a)}."
            f"{wait} You meet {f['friend']} for {d} minutes from {clock(s)} to {clock(s+d)}.")

def repair(facts, key, before, after, old, following):
    # Rank feasible bridges using the original lexicographic tie breaks.
    def candidates():
        for value in range(1,1440):
            a, b = value-before, after-value
            if not a or not b or not feasible({**facts,key:value}):
                continue
            yield (max(abs(a),abs(b)) > 30, (a>0)!=(old>0), (b>0)!=(following>0),
                   a%5!=0 or b%5!=0, abs(abs(a)-15)+abs(abs(b)-15),
                   abs(value-facts[key]), value)
    return min(candidates())[-1]

def observation(patterns, depth, key, delta):
    assert delta
    signs = ('EARLIER','LATER') if key in ('opening','closing') else ('SHORTER','LONGER')
    sign = signs[delta>0]
    text = patterns[key].format(depth=depth, amount=f'{abs(delta)} minutes {sign}')
    if depth == 0:
        extra = f' Its opening is now exactly 15 minutes {sign.lower()} than the original user-provided availability opening.'
        text = text.replace(' Original departure', extra + ' Original departure')
    return text

def construct(data):
    public, oracle = {}, []
    audit = dict(initial=0,repaired=0,preserved=0)
    for row in data['cases']:
        case = row['case']
        assert case not in public and len(row['updates']) == 10
        p0 = row['original_facts']
        original = [dict(p0,opening=p0['opening']+15)]
        for key, delta in row['updates']:
            last = original[-1]
            original.append({**last,key:last[key]+delta})
        states = [f.copy() for f in original]
        if not feasible(states[0]):
            states[0]['opening'] = p0['opening']-15
            audit['initial'] += 1
        for i,(key,delta) in enumerate(row['updates'],1):
            f = states[i]
            if feasible(f):
                audit['preserved'] += 1
                continue
            next_key, following = row['updates'][i]
            assert next_key == key and feasible(states[i+1])
            f[key] = repair(f,key,states[i-1][key],states[i+1][key],delta,following)
            audit['repaired'] += 1
        gold = {k:v for k,v in row.items() if k!='updates'}
        gold.update(p0_facts=p0,p0=solution(p0),p1_facts=states[0],p1=solution(states[0]),
                    impossible_depth=None,steps=[])
        source = row['source'].split('Your response')[0]
        item = dict(case=case,shard=row['shard'],batch=0,cohort=row['cohort'],
                    prompt=data['prompt'].format(source=source),steps=[])
        previous = p0
        for i,f in enumerate(states):
            key = row['updates'][i-1][0] if i else 'opening'
            assert {k for k in f if f[k]!=previous[k]} == {key}
            delta = f[key]-previous[key]
            obs = observation(data['patterns'],i,key,delta)
            event = dict(depth=i,field=key,delta=delta,observation=obs)
            if i:
                if feasible(original[i]):
                    assert f == original[i]
                gold['steps'].append(dict(event,facts=f,feasible=True,target=solution(f)))
                item['steps'].append(dict(event,instruction=data['instruction']))
            else:
                if 'slack_bin' in row:  # Preserve the original initial event schema.
                    event = dict(depth=0,observation=obs)
                item['event0'] = dict(event,instruction=data['instruction'])
            previous = f
        oracle.append(gold)
        public[case] = item
    assert len(public)==100 and audit==dict(initial=6,repaired=73,preserved=927)
    return public,oracle,audit

def generate(root, tokenizer):
    from dataset.generate import build
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SOURCE_SHA
    events,oracle,audit = construct(json.loads(SOURCE.read_text()))
    model = root/'model'
    model.mkdir(parents=True)
    (root/'scorer').mkdir()
    (model/'events.json').write_text(json.dumps(events))
    (model/'public.sha256').write_text(PUBLIC_SHA)
    raw = json.dumps(oracle,sort_keys=True,separators=(',',':')).encode()
    (root/'scorer/oracle.json').write_bytes(raw)
    assert hashlib.sha256(raw).hexdigest()==ORACLE_SHA
    build(model,tokenizer)
    audit.update(source=SOURCE_SHA,public=PUBLIC_SHA,oracle=ORACLE_SHA)
    (root/'manifest.json').write_text(json.dumps(audit,indent=2))
    return audit
