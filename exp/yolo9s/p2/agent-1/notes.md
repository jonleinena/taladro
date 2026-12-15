# p2 agent-1
Base 0.56664. CPU probe on calib seed 42, topleft. First 32 images show second class BN normalized mean RMS drift .199/.177/.219 and median SD ratios 1.086/1.062/1.129. Max gamma channels (13.68/26.86/27.61) SD ratios .996/1.006/1.068, relatively well matched. Box BNs much less displaced.
0001 hypothesis: gently blend 10% of measured class tower moments to compensate distribution shift while preserving learned score calibration. Measure all layers on unmodified activations.

600-image results (3968 post-NMS boxes with score >.08 and best same-class IoU >.4). Largest gamma SD ratios .970/.977/1.053, vs second BN channel medians 1.052/1.047/1.092. Box tower second BN medians 1.001/.959/.951. 0001 smoke passed, 141s edit cost so use CPU estimates for future moments.
0002 hypothesis: tilt DFL logits toward larger right distances (+.04/bin on all scales), smaller left (-.025 P3/P4), and P3 top +.035, bottom -.03. Isolated +.04 right tilt improved matched IoU by .000141/.000098/.000094, same sign for score>.5. P3 top/bottom opposite tilts improve high-score IoU by .000151/.000148. Other sides inconsistent, leave alone.
0001 kept, 0.56681050 (+.0001705). Dev edit took 29s.
