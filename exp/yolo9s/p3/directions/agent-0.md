# agent-0: score calibration across scales (p3)

The parent already contains BN, box and fusion edits and a cross-scale temperature (soften P3,
sharpen P5 about 6% around logit 0.8; see p2 agent-0's edits). Look for what else differs between the scales' score distributions on calib
(per-scale pivot, per-scale bias offset common to all classes). Small steps.
