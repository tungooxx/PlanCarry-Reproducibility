"""Explicit read route for Qwen2, with external FP32 checkpoint sidecar."""
from contextvars import ContextVar
from contextlib import contextmanager
from pathlib import Path
import hashlib
import torch
from torch import nn

enabled = ContextVar("pc_read", default=False)

@contextmanager
def route(active):
    if type(active) is not bool:
        raise TypeError("explicit boolean read route required")
    token = enabled.set(active)
    try:
        yield
    finally:
        enabled.reset(token)

def install(model):
    if hasattr(model, "pc_reader"):
        raise ValueError("reader already installed")
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    modules = nn.ModuleDict()
    for i, layer in enumerate(base.model.layers):
        for key in ("q_proj", "o_proj"):
            proj = getattr(layer.self_attn, key)
            delta = nn.Sequential(nn.Linear(proj.in_features, 8, bias=False),
                                  nn.Linear(8, proj.out_features, bias=False))
            nn.init.zeros_(delta[1].weight)
            modules[f"{i}_{key}"] = delta.to(device=proj.weight.device, dtype=torch.float32)
            def apply(module, args, result, branch=delta):
                if enabled.get():
                    return result + (2 * branch(args[0].float())).to(result.dtype)
                return result
            proj.register_forward_hook(apply)
    model.add_module("pc_reader", modules)
    return modules

def add_reader_grad(model, scaled_loss, ce_loss=None, diagnostics=None):
    params = list(model.pc_reader.parameters())
    grads = torch.autograd.grad(scaled_loss, params, retain_graph=True)
    if diagnostics is not None and ce_loss is not None:
        # Local segment CE, not the state loss or future-bank adjoint.
        ce = torch.autograd.grad(ce_loss, params, retain_graph=True)
        with torch.no_grad():
            k2 = sum(g.detach().float().square().sum() for g in grads)
            c2 = sum(g.detach().float().square().sum() for g in ce)
            dot = sum((g.detach().float()*h.detach().float()).sum() for g,h in zip(grads,ce))
            denom = (k2*c2).sqrt()
            diagnostics.update(kd_ce_cosine=float((dot/denom).clamp(-1,1)) if float(denom)>0 else None,
                               local_ce_scaled_norm=float(c2.sqrt()))
        del ce
    norm = torch.zeros((), device=scaled_loss.device)
    for p, g in zip(params, grads):
        if p.grad is None:
            p.grad = g.detach().clone()
        else:
            p.grad.add_(g.detach())
        norm += g.detach().float().square().sum()
    if not torch.isfinite(norm):
        raise FloatingPointError("invalid reader gradients")
    return norm.sqrt().item()

def save_reader(model, folder):
    path = Path(folder)/"reader.pt"
    torch.save(model.pc_reader.state_dict(), path)
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_reader(model, folder, expected):
    path = Path(folder)/"reader.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("reader digest mismatch")
    model.pc_reader.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)

