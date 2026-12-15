"""P4 middlebias calibration: logit slope delta 0.0, offset -0.006, mean residual coefficient 0.0"""
def edit(model,ctx):
    layer=model.head.class_convs[1][2]
    w,b=layer.weight,layer.bias
    w.add_(w*0.0+w.mean(0)*0.0)
    b.add_(b*0.0+(18+b.mean())*0.0+-0.006)
