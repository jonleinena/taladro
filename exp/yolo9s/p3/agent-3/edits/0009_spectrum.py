"""anchor layer 1 scales 012 adjust tail modes by -5.0% to balance detail and shared signal."""
import torch
def edit(model,ctx):
    for i in [0, 1, 2]:
        layer=model.head.anchor_convs[i][1]
        for w in getattr(layer,"conv",layer).weight.flatten(1).chunk(4):
            u,s,v=torch.linalg.svd(w.double().cpu(),full_matrices=False)
            k=slice(4*len(s)//5,None)
            w.add_(((u[:,k]*s[k])@v[k]).to(w),alpha=-0.05)
