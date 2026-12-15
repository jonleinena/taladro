"""Favor backbone detail over upsampled context in P3 fusion to reduce poorly localized scores."""
def edit(model, ctx):
    w = model.neck.elan_up2.conv1.conv.weight
    w[:, :192].mul_(0.975)
    w[:, 192:].mul_(1.025)
