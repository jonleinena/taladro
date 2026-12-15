# Backbone channel pruning

Inspect early backbone convs for channels with negligible post-activation variance on calib but appreciable downstream weights. First attenuate their contributions slightly in a single consumer conv, compensating the mean shift in its following BN running mean where appropriate. This tests whether weak channels add noise while preserving the typical response. Check held-out calib activations before eval. Avoid head SVD, neck fusion and BN recalibration.
