# agent-1: box quality through the DFL bins (p3)

b298a9a gained +0.00024 by tilting DFL bin biases (`head.anchor_convs[i][2].bias`, 4 sides x 16
bins) for horizontal offsets and P3 vertical offsets, with signs matched to calib IoU residuals.
Extend it: per side and per scale residuals of predicted vs labelled box edges on calib, the
sharpness of the bin distributions (temperature on the DFL logits per scale), and P4/P5 sides not
yet corrected. mAP50-95 rewards IoU gains at the 0.75-0.95 thresholds.
