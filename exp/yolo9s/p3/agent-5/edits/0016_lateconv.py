"""Scale low variance inputs of elan2.conv3[1] by 0.97 preserving mean (lateconv)"""
def edit(model, ctx):
    layer = model.backbone.elan2.conv3[1]
    for i, mean in [(50,-.201617),(38,-.2047),(56,-.200355)]:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_((.03) * mean * w.sum((1,2)))
        w.mul_(1 - (.03))
