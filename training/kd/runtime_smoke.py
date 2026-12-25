import copy,tempfile,torch
from pathlib import Path
from transformers import Qwen2Config,Qwen2ForCausalLM
from persisted_train import train_row,forward_segment,restore
from direct_runtime import State,save_bank
from segments import split_row
from balanced import make_plan,coefficients
from joint import handoff_plan
import torch.nn.functional as F
def row(holds):
    spans=[[5+6*i,7+6*i+(i%2)] for i in range(len(holds)+1)];n=spans[-1][1];ids=list(range(3,3+n))
    return dict(id='tiny',case='tiny',input_ids=ids,position_ids=list(range(n)),labels=[v if any(a<=i<b for a,b in spans) else -100 for i,v in enumerate(ids)],boundaries=[[2,a-1,b] for a,b in spans[:-1]],assistant_spans=spans,holds=holds)
def reference(m,r,weights=None):
    n=len(r['input_ids']);p=torch.arange(n);q,k=p[:,None],p[None,:];allowed=k<=q
    for seg in split_row(r)[:-1]:
        if seg['drop'] is not None:
            lo,hi=seg['drop'];allowed &= ~((q>=seg['end'])&(k>=lo)&(k<hi))
    mask=torch.zeros((1,1,n,n)).masked_fill(~allowed[None,None],torch.finfo(torch.float32).min)
    z=m(input_ids=torch.tensor([r['input_ids']]),position_ids=p[None,:],attention_mask=mask,use_cache=False)
    y=torch.tensor(r['labels'])
    if weights is None:
        loss=F.cross_entropy(z.logits[0,:-1].float(),y[1:],ignore_index=-100,reduction='mean')
    else:
        terms=[]
        for (lo,hi),w in zip(r['assistant_spans'],weights):
            terms.append(w*F.cross_entropy(z.logits[0,lo-1:hi-1].float(),y[lo:hi],reduction='mean'))
        loss=sum(terms)
    loss.backward();return float(loss.detach())
def run():
    torch.set_num_threads(2);torch.manual_seed(6120616)
    cfg=Qwen2Config(vocab_size=97,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=4096,eos_token_id=2,pad_token_id=0,attention_dropout=0.)
    cfg._attn_implementation='sdpa'
    fixtures=[row(h) for h in ([False],[False,True,False],[False,False,True,True,False,False,False,False,False,False])]
    plan=make_plan([split_row(r) for r in fixtures],3)
    for r,weighted,phase in [(r,w,p) for w in (False,True) for r in fixtures for p in (1,2)]:
        holds=r['holds'];a=Qwen2ForCausalLM(cfg).eval();b=copy.deepcopy(a).eval()
        weights=coefficients(split_row(r),plan) if weighted else None
        with tempfile.TemporaryDirectory() as td:
            modes=handoff_plan([r],phase)[r['id']]
            result=train_row(a,r,td,'tiny',verify_replay=True,segment_weights=weights,handoffs=modes);loss=reference(b,r,weights)
            assert result['live_checks']==modes.count('LIVE') and result['handoffs']==modes
            assert abs(result['objective_loss']-loss)<2e-5,(result,loss)
            va=[];vb=[]
            for (na,pa),(nb,pb) in zip(a.named_parameters(),b.named_parameters()):
                assert na==nb and (pa.grad is None)==(pb.grad is None),na
                if pa.grad is not None:
                    assert torch.allclose(pa.grad,pb.grad,rtol=3e-3,atol=3e-5),(na,(pa.grad-pb.grad).abs().max().item())
                    va.append(pa.grad.flatten());vb.append(pb.grad.flatten())
            assert torch.nn.functional.cosine_similarity(torch.cat(va),torch.cat(vb),dim=0)>.99999
            assert result['banks']==len(holds) and min(result['bank_adjoint_l1'])>0 and len(result['segments'])==len(holds)+1
            assert [x['hold'] for x in result['commits']]==holds
            with torch.no_grad():s,_=forward_segment(a,State(),r,split_row(r)[0],False)
            p=Path(td)/'corrupt.pt';h=save_bank(s,p,'tiny');p.write_bytes(p.read_bytes()+b'x')
            try:restore(a,p,'tiny',h)
            except ValueError:pass
            else:raise AssertionError('corrupt bank accepted')
            print('G16B_TINY_MASK_VJP_PARITY',weighted,phase,len(holds),holds,result['objective_loss'],loss,'min_bank_adj',min(result['bank_adjoint_l1']),flush=True)
    print('G16B_TINY_GATE_PASS',flush=True)
if __name__=='__main__':run()
