"""Scale low variance inputs of elan2.conv2[1] by 0.96 preserving mean (noisyconv)"""
def edit(model, ctx):
    layer = model.backbone.elan2.conv2[1]
    for i, mean in [(48,.001691)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.04) * mean * w.sum((1,2)))
        w.mul_(1 - (.04))
