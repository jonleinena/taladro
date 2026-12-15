"""Soften fine scale logits to correct small box undercoverage."""
import torch

def edit(model, ctx):
    for i, tower in enumerate(model.head.anchor_convs):
        layer = tower[2]
        bins = torch.arange(16, device=layer.bias.device)
        for param in (layer.bias, layer.weight):
            z = param.view(4,16,-1)
            b = bins[:,None]
            bias = param is layer.bias
            z.add_(z*(-.012 if i==0 else 0))
