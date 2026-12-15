"""Sharpen P5 relative to P3 around logit .2 based on calib IoU coverage (0.09)"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        a = 0.09 * (i-1)
        w.mul_(1+a)
        b.sub_(.2).mul_(1+a).add_(.2)
