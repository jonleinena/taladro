"""Reduce shared row contribution to favor class specificity extend"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        w.sub_(0.022750000000000003*w.mean(0))
