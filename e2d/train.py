"""Training loop and evaluation (bits per byte)."""
import math, os, glob, hashlib, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

@torch.no_grad()
def evaluate(model_or_fn, vb):
    tot = 0.0
    dev = next(model_or_fn.parameters()).device if isinstance(model_or_fn, nn.Module) else torch.device("cpu")
    for x, y in vb:
        x, y = x.to(dev), y.to(dev)
        if callable(model_or_fn) and not isinstance(model_or_fn, nn.Module):
            lg = model_or_fn(x)
        else:
            lg = model_or_fn(x)
        tot += F.cross_entropy(lg.view(-1, lg.size(-1)), y.view(-1)).item()
    return tot / len(vb) / math.log(2)  # bits per byte


def train(model, data, steps, bs=32, lr=3e-3, warm=50, vb=None, eval_every=0, params=None,
          grad_hook=None, log=None, min_lr_frac=0.1, wd=0.0, on_step=None):
    params = list(params) if params is not None else [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=wd)  # params may be groups with "lr_mult"
    if params and isinstance(params[0], dict): params = [p for g in params for p in g["params"]]
    hist, t0 = [], time.time()
    for s in range(steps):
        f = min(1, (s + 1) / warm) if warm else 1.0
        cos = min_lr_frac + (1 - min_lr_frac) * 0.5 * (1 + math.cos(math.pi * s / max(1, steps)))
        for gp in opt.param_groups: gp["lr"] = lr * f * cos * gp.get("lr_mult", 1.0)
        x, y = data.batch(bs)
        dev = params[0].device; x, y = x.to(dev), y.to(dev)
        loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        if grad_hook: grad_hook()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if on_step: on_step(s)
        if vb is not None and eval_every and ((s + 1) % eval_every == 0 or s == steps - 1):
            model.eval(); v = evaluate(model, vb); model.train()
            hist.append((s + 1, v))
            if log: log(f"  step {s+1} train {loss.item()/math.log(2):.3f} val {v:.4f} ({time.time()-t0:.0f}s)")
    return hist

