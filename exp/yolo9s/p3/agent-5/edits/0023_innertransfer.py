"""Scale low variance inputs of elan1.conv3 by 0.95 preserving mean (innertransfer)"""
def edit(model, ctx):
    layer = model.backbone.elan1.conv3
    for i, mean in [(3,.282652),(26,.570779)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.05) * mean * w.sum((1,2)))
        w.mul_(1 - (.05))
