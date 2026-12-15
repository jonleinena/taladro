"""P4 box centered SVD modes 0,1 by -0.2%, excluding softmax null direction."""
import torch
def edit(model,ctx):
    for w in model.head.anchor_convs[1][2].weight.flatten(1).chunk(4):
        x=w.double().cpu()
        u,s,v=torch.linalg.svd(x-x.mean(0),full_matrices=False)
        k=slice(0,1)
        w.add_(((u[:,k]*s[k])@v[k]).to(w),alpha=-0.002)
