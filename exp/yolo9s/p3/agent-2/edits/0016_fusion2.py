"""Shift neck.elan_up1.conv2.0.conv3.conv first input group by +0.020 against second to improve calib score separation."""
def edit(model, ctx):
    weight = model.get_submodule("neck.elan_up1.conv2.0.conv3.conv").weight
    weight[:, :48].mul_(1.02)
    weight[:, 48:].mul_(0.98)
