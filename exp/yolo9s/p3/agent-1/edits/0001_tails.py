"""Suppress distant P4 and P5 DFL tails to reduce excess edge distances."""
import torch

def edit(model, ctx):
    for i, tower in enumerate(model.head.anchor_convs):
        layer = tower[2]
        bins = torch.arange(16, device=layer.bias.device)
        for param in (layer.bias, layer.weight):
            z = param.view(4,16,-1)
            b = bins[:,None]
            bias = param is layer.bias
            z.add_((-.003*(b-2).square() if bias and i else 0))
