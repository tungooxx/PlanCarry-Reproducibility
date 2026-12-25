"""Sparse teacher distributions and a writer-only VJP."""
import torch

def bins(logits, ids):
    p = logits.float().softmax(-1)
    head = p.gather(1, ids)
    tail = p.scatter(1, ids, 0.).sum(1, keepdim=True)
    b = torch.cat([head, tail], 1).clamp_min(1e-8)
    return b / b.sum(1, keepdim=True)

@torch.no_grad()
def select_targets(f, r, y, eligible):
    idx = torch.as_tensor(list(eligible), dtype=torch.long, device=f.device)
    f, r, y = f[idx].float(), r[idx].float(), y[idx]
    def gold(x):
        return x.softmax(-1).gather(1, y[:,None]).flatten()
    w = gold(f) - gold(r)
    take = (f.argmax(1) == y) & (w > 0)
    f = f[take]
    ids = f.topk(32, dim=1).indices
    return dict(indices=idx[take].cpu(), w=w[take].cpu(),
                ids=ids.int().cpu(), p=bins(f, ids).cpu())

def grouped_kl(logits, target):
    i,w,ids,p = [target[k].to(logits.device) for k in ('indices','w','ids','p')]
    if not i.numel():
        return logits[:0].float().sum()
    c = bins(logits.index_select(0,i), ids.long())
    d = ((.6*p - .4*c) * (p.log()-c.log())).sum(1)
    return (w*d).sum()/w.sum().clamp_min(1.)

def plan_adjoint(loss, leaves, positions, body):
    if not leaves:
        return []
    keep = set(body)
    mask = torch.tensor([i in keep for i in positions], device=leaves[0].device)[None,None,:,None]
    gradients = torch.autograd.grad(loss, leaves, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(x) if g is None else g.masked_fill(~mask, 0.)
            for x,g in zip(leaves,gradients)]
