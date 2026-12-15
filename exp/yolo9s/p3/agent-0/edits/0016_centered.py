"""P4 centered calibration: logit slope delta -0.005, offset -0.002, mean residual coefficient -0.008"""
def edit(model,ctx):
    layer=model.head.class_convs[1][2]
    w,b=layer.weight,layer.bias
    w.add_(w*-0.005+w.mean(0)*-0.008)
    b.add_(b*-0.005+(18+b.mean())*-0.008+-0.002)
