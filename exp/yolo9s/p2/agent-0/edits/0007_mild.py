"""Transfer net 6 percent calibration from fb0c790 onto BN and DFL parent"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        a = [-0.06, 0, 0.06][i]
        w.mul_(1+a)
        b.mul_(1+a).add_([0.048, 0, -0.048][i])
