"""Increase P3 detail in bottom-up P4 fusion to selectively suppress low-IoU detections."""
def edit(model, ctx):
    w = model.neck.elan_down1.conv1.conv.weight
    w[:, :96].mul_(1.025)
    w[:, 96:].mul_(0.975)
