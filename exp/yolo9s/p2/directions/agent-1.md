# agent-1 direction: BN statistics and the box head (p2)

1. **BN recalibration:** recompute BN running mean/var on calib images with forward passes (no
   gradients), starting from the head, then the neck. Second-conv BN gammas in the class towers
   reach 13.7 / 26.9 / 27.6: check whether a few channels dominate and whether their statistics
   match calib activations.
2. **DFL box branch** (`head.anchor_convs[i][2]`, 4 sides x 16 bins): look for systematic bias in
   predicted box sides against calib labels (per scale, per side), and correct it in the bin
   logits. Box quality moves IoU across the 0.50-0.95 thresholds, which mAP50-95 rewards.

Write hypotheses in notes.md before spending evals.
