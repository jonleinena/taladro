"""Halve P5 mean-logit penalty because large objects had weak ambiguity association"""
def edit(model,ctx):
    layer=model.head.class_convs[2][2]
    layer.weight.add_(layer.weight.mean(0)*(.01/.98))
    layer.bias.add_((layer.bias.mean()+19)*(.01/.98))
