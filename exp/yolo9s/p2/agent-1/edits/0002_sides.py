"""Correct horizontal DFL bias across levels and vertical offset on P3 using matched calibration boxes."""
def edit(model, ctx):
    import torch
    slopes = ((-.025,.035,.04,-.03), (-.025,0,.04,0), (0,0,.04,0))
    for tower, slope in zip(model.head.anchor_convs, slopes):
        bias = tower[2].bias.view(4,16)
        bins = torch.arange(16, device=bias.device, dtype=bias.dtype)
        bias.add_(bias.new_tensor(slope)[:,None]*(bins-4))
