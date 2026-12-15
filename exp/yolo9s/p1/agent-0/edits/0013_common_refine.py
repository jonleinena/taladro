"""Try smaller shared attenuation 0.0167"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        w.sub_(0.016666666666666666*w.mean(0))
