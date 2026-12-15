"""Retract P5 left edges with persistent excess."""
import torch

def edit(model, ctx):
    for i, tower in enumerate(model.head.anchor_convs):
        layer = tower[2]
        bins = torch.arange(16, device=layer.bias.device)
        for param in (layer.bias, layer.weight):
            z = param.view(4,16,-1)
            b = bins[:,None]
            bias = param is layer.bias
            z.add_((-.021*b*torch.tensor([1,0,0,0],device=z.device)[:,None,None] if bias and i==2 else 0))
