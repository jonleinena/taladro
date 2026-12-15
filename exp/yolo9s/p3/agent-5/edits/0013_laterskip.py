"""Scale low variance inputs of elan2.conv3[0].conv2 by 0.95 preserving mean (laterskip)"""
def edit(model, ctx):
    layer = model.backbone.elan2.conv3[0].conv2
    for i, mean in [(30,-.166911),(22,-.206141)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.05) * mean * w.sum((1,2)))
        w.mul_(1 - (.05))
