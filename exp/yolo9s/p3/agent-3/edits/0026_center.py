"""P3 box centered SVD modes 11,15 by -6.0%, excluding softmax null direction."""
import torch
def edit(model,ctx):
    for w in model.head.anchor_convs[0][2].weight.flatten(1).chunk(4):
        x=w.double().cpu()
        u,s,v=torch.linalg.svd(x-x.mean(0),full_matrices=False)
        k=slice(11,15)
        w.add_(((u[:,k]*s[k])@v[k]).to(w),alpha=-0.06)
