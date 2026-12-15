"""Move to 6 percent around .8 from fixed-match class AP proxy"""

def edit(model, ctx):
    import torch
    for i, tower in enumerate(model.head.class_convs):
        w = tower[2].weight.flatten(1)
        b = tower[2].bias
        a = [0.03296703296703285, 0, -0.02752293577981657][i]
        w.mul_(1+a)
        b.mul_(1+a).add_([0.02940659340659341, 0, -0.0304954128440367][i])
