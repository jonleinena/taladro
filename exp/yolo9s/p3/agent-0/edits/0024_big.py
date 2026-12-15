"""P5 big calibration: logit slope delta -0.005, offset 0.001, mean residual coefficient -0.008"""
def edit(model,ctx):
    layer=model.head.class_convs[2][2]
    w,b=layer.weight,layer.bias
    w.add_(w*-0.005+w.mean(0)*-0.008)
    b.add_(b*-0.005+(19+b.mean())*-0.008+0.001)
