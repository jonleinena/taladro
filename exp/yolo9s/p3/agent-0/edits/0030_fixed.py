"""P5 fixed calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.004"""
def edit(model,ctx):
    layer=model.head.class_convs[2][2]
    w,b=layer.weight,layer.bias
    w.add_(w*0.0+w.mean(0)*-0.004)
    b.add_(b*0.0+(19+b.mean())*-0.004+0.0)
