"""Scale low variance inputs of elan2.conv2[0].conv3 by 0.95 preserving mean (join)"""
def edit(model, ctx):
    layer = model.backbone.elan2.conv2[0].conv3
    for i, mean in [(44,-.103987),(43,-.05677)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.05) * mean * w.sum((1,2)))
        w.mul_(1 - (.05))
