"""Adjust class contrast +1.5% for cosine above 0.45, centered=True, targeting confusion."""
import torch
def edit(model,ctx):
    for tower in model.head.class_convs:
        w=tower[2].weight.flatten(1)
        x=w-w.mean(0) if True else w
        u=torch.nn.functional.normalize(x)
        a=((u@u.T)>0.45).float().fill_diagonal_(0)
        n=a.sum(1,keepdim=True)
        w.add_((n*w-a@w)/n.clamp_min(1),alpha=0.015)
