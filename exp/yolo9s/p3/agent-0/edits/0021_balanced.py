"""P4 balanced calibration: logit slope delta -0.004, offset -0.002, mean residual coefficient -0.006"""
def edit(model,ctx):
    layer=model.head.class_convs[1][2]
    w,b=layer.weight,layer.bias
    w.add_(w*-0.004+w.mean(0)*-0.006)
    b.add_(b*-0.004+(18+b.mean())*-0.006+-0.002)
