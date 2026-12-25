"""Non-reentrant decoder rematerialization with a private per-call KV cache.

Only the original forward publishes cache output. Recompute during backward
cannot mutate the real carried bank. Existing dropout RNG replay is unchanged.
"""
import functools
import torch
from torch.utils.checkpoint import checkpoint
from transformers.cache_utils import DynamicCache

def wrap_layer(layer):
    original=layer.forward
    index=layer.self_attn.layer_idx
    @functools.wraps(original)
    def forward(*args,**kwargs):
        cache=kwargs.get('past_key_values')
        if cache is None or not layer.training or not torch.is_grad_enabled():
            return original(*args,**kwargs)
        assert isinstance(cache,DynamicCache),type(cache)
        if len(cache.layers)>index and cache.layers[index].keys is not None and cache.layers[index].keys.numel():
            old_k=cache.layers[index].keys
            old_v=cache.layers[index].values
        else:
            old_k=old_v=None
        # Capture immutable inputs; never close over the externally mutable cache.
        clean={k:v for k,v in kwargs.items() if k!='past_key_values'}
        from reader import enabled, route
        captured = enabled.get()
        def replay(k,v,*inputs,**kw):
            private=DynamicCache()
            if k is not None:
                private.update(k,v,index)
            with route(captured):
                h=original(*inputs,past_key_values=private,**kw)
            p=private.layers[index]
            return h,p.keys,p.values
        h,k,v=checkpoint(replay,old_k,old_v,*args,use_reentrant=False,preserve_rng_state=True,**clean)
        # Commit once to the external bank. The local replay only touches private.
        if len(cache.layers)>index and cache.layers[index].keys is not None and cache.layers[index].keys.numel():
            cache.layers[index].keys=k
            cache.layers[index].values=v
        else:
            cache.update(k,v,index)
        return h
    return forward

def install_cache_safe_checkpointing(model):
    # Works with both native Qwen2 and PEFT wrapper. No HF global checkpoint flag.
    core=model.get_base_model() if hasattr(model,'get_base_model') else model
    layers=core.model.layers
    assert len(layers)==model.config.num_hidden_layers
    assert not getattr(model,'is_gradient_checkpointing',False)
    for l in layers:
        assert not getattr(l,'_plancarry_checkpoint_installed',False)
        l.forward=wrap_layer(l)
        l._plancarry_checkpoint_installed=True
    return len(layers)
