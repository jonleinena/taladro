"""Scale low variance inputs of elan2.conv2[0].conv2 by 0.95 preserving mean (skiptransfer)"""
def edit(model, ctx):
    layer = model.backbone.elan2.conv2[0].conv2
    for i, mean in [(43,-.120072),(9,.008999)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.05) * mean * w.sum((1,2)))
        w.mul_(1 - (.05))
