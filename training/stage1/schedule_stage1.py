import random
GLOBAL_BATCH=8
def expected_steps(n):return (n+GLOBAL_BATCH-1)//GLOBAL_BATCH
def make_batches(rows,seed):
    ix=list(range(len(rows)));random.Random(seed).shuffle(ix)
    return [ix[i:i+GLOBAL_BATCH] for i in range(0,len(ix),GLOBAL_BATCH)]
def assign(rows,batch,world):
    out=[[] for _ in range(world)];cost=[0]*world
    for i in sorted(batch,key=lambda i:len(rows[i]['input_ids']),reverse=True):
        j=min(range(world),key=lambda j:(cost[j],j))
        out[j].append(i);cost[j]+=len(rows[i]['input_ids'])
    return out
