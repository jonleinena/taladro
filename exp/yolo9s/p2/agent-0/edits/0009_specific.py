"""Penalize broad class activation at fixed score using mean class logit residual"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        center = (-17.,-18.,-19.)[i]
        w.sub_(.02*w.mean(0))
        b.sub_(.02*(b.mean()-center))
