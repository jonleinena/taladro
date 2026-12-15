"""Scale low variance inputs of conv1 by 0.9 preserving mean (weakset)"""
def edit(model, ctx):
    layer = model.backbone.conv1
    for i, mean in [(24,.06778),(31,.056025),(23,.092628),(22,.086714),(18,.080465)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.10) * mean * w.sum((1,2)))
        w.mul_(1 - (.10))
