# agent-0 direction: per-scale calibration of the class head (p2)

Known from p1 (yolo9s/p1/agent-0): scaling P5 class logits up and P3 down around logit 0.2
(`w *= 1+a`, `b = (b-0.2)*(1+a)+0.2`, `a = 0.09*(i-1)`) gave dev +0.00013. Adding calib size
priors to the biases (0001) hurt (-0.00012). High-confidence P3 detections cover fewer IoU
thresholds than P5 ones on calib (0.78 vs 0.92 mean threshold coverage).

1. Push the per-scale temperature idea further: tune the pivot and strength per scale from calib
   statistics (IoU coverage vs score per scale), rather than guessing values with evals.
2. Per (scale, class) temperature for classes with enough calib instances.
3. Box-quality-aware score: scales whose boxes are worse at high IoU should rank lower at equal
   class confidence.
