# agent-0: score calibration across scales (p3)

The parent already contains BN and fusion edits. Cross-scale temperature (soften P3, sharpen P5
about 6% around logit 0.8) gained +0.0001 on top of earlier chains in p2; re-test it on this
parent first, then look for what else differs between the scales' score distributions on calib
(per-scale pivot, per-scale bias offset common to all classes). Small steps.
