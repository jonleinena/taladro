"""Scale low variance inputs of elan1.conv4 by 0.95 preserving mean (bypassmore)"""
def edit(model, ctx):
    layer = model.backbone.elan1.conv4
    for i, mean in [(35,.063475),(67,.282652),(90,.570779)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.05) * mean * w.sum((1,2)))
        w.mul_(1 - (.05))
