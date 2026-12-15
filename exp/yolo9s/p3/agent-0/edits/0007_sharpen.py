"""P5 sharpen calibration: logit slope delta 0.02, offset -0.016, mean residual coefficient 0.0"""
def edit(model,ctx):
    layer=model.head.class_convs[2][2]
    w,b=layer.weight,layer.bias
    w.add_(w*0.02+w.mean(0)*0.0)
    b.add_(b*0.02+(19+b.mean())*0.0+-0.016)
