"""P3 ambiguity calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.008"""
def edit(model,ctx):
    layer=model.head.class_convs[0][2]
    w,b=layer.weight,layer.bias
    w.add_(w*0.0+w.mean(0)*-0.008)
    b.add_(b*0.0+(17+b.mean())*-0.008+0.0)
