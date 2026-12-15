"""P5 weak calibration: logit slope delta -0.002, offset 0.001, mean residual coefficient -0.004"""
def edit(model,ctx):
    layer=model.head.class_convs[2][2]
    w,b=layer.weight,layer.bias
    w.add_(w*-0.002+w.mean(0)*-0.004)
    b.add_(b*-0.002+(19+b.mean())*-0.004+0.001)
