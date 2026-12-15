"""P4 box centered SVD modes 11,13 by -1.0%, excluding softmax null direction."""
import torch
def edit(model,ctx):
    for w in model.head.anchor_convs[1][2].weight.flatten(1).chunk(4):
        x=w.double().cpu()
        u,s,v=torch.linalg.svd(x-x.mean(0),full_matrices=False)
        k=slice(11,13)
        w.add_(((u[:,k]*s[k])@v[k]).to(w),alpha=-0.01)
