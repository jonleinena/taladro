"""Favor finer levels for stronger midrange precision reverse"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        b.add_(-0.12*(1-i))
