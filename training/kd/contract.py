"""Exact S2 data adapter and deterministic two-rank schedule."""
import json,hashlib,math,random,collections
from pathlib import Path
from segments import split_row
from balanced import make_plan,coefficients
SEED=612082
EPOCHS=3
STEPS=78
TRAIN_ROWS=617
VAL_ROWS=67
TRAIN_BOUNDARIES=2810
VAL_BOUNDARIES=327
TRAIN_TARGETS=246034
VAL_TARGETS=27700
def handoff_view(epoch):
 assert 1<=epoch<=EPOCHS
 return (epoch-1)%2
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def convert(r):
 assert r['split'] in ('train','validation')
 h=r['boundaries'];pub=r['public_end']
 out={k:r[k] for k in ('id','case','source','family','split','input_ids','position_ids','labels')}
 out.update(kind='recorded_recurrent',boundaries=[[pub,*z['commit']] for z in h],assistant_spans=[x['body'] for x in r['commits']],holds=[False]*len(h),target_statuses=['RECORDED']*(len(h)+1),handoff_views=r['transport_views'])
 ss=split_row(out)
 cur=[]
 for j,s in enumerate(ss):
  cur+=list(range(s['start'],s['end']))
  assert len(cur)<=4096
  if j<len(h):
   a,b=s['drop'];cur=[i for i in cur if not a<=i<b]
   assert cur==h[j]['retained_positions'] and s['end']==h[j]['logical_next']
  if j:assert len(cur)<=4096
 assert len(h)>=2 and len(h)<=10
 assert out['handoff_views']==[['LIVE' if (j+phase)%2==0 else 'DISK' for j in range(len(h))] for phase in (0,1)]
 return out
def batches(rows,epoch):
 assert len(rows)==TRAIN_ROWS and 1<=epoch<=EPOCHS
 rng=random.Random(SEED+epoch)
 # Randomize before sorting to give independent epoch permutations within depth.
 ix=list(range(len(rows)));rng.shuffle(ix)
 ix.sort(key=lambda i:len(rows[i]['boundaries']),reverse=True)
 out=[[] for _ in range(STEPS)]
 # Snake fill by depth distributes long rows; randomize batch and within batch.
 for j,i in enumerate(ix):
  a,b=divmod(j,STEPS);out[b if a%2==0 else STEPS-1-b].append(i)
 for b in out:rng.shuffle(b)
 rng.shuffle(out)
 assert sorted(map(len,out))==[7]*7+[8]*71
 return out
def cost(r):
 # Approximate compute by full tokens and recurrent segment overhead.
 return len(r['input_ids'])+100*len(r['boundaries'])
def assign(rows,batch):
 parts=[[],[]];load=[0,0]
 for i in sorted(batch,key=lambda i:cost(rows[i]),reverse=True):
  elig=[j for j in (0,1) if len(parts[j])<math.ceil(len(batch)/2)]
  j=min(elig,key=lambda j:(load[j],len(parts[j]),j))
  parts[j].append(i);load[j]+=cost(rows[i])
 assert sorted(parts[0]+parts[1])==sorted(batch)
 return parts
def plan(rows):return make_plan([split_row(r) for r in rows],STEPS)
def make_schedule(rows):
 p=plan(rows)
 return dict(seed=SEED,epochs=EPOCHS,steps_per_epoch=STEPS,depth_plan=p,epochs_schedule={str(e):[assign(rows,b) for b in batches(rows,e)] for e in range(1,EPOCHS+1)})
def read_rows(p):return [json.loads(l) for l in Path(p).read_text().splitlines()]
def write_rows(p,rows):Path(p).write_text(''.join(json.dumps(r,separators=(',',':'),ensure_ascii=False)+'\n' for r in rows))
