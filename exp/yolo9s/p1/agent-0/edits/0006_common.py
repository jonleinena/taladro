"""Reduce shared row contribution to favor class specificity (0.035)"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        w.sub_(0.035*w.mean(0))
