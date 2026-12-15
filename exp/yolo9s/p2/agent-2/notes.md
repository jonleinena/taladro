# Agent 2
Base 0.56664. Neck ELAN conv1/4 fusion singular spectra smooth (largest adjacent ratio in bottom half <=1.25). Internal elan_up1.conv2.0.conv3 has 85.7x isolated final mode but only 4e-10 of centered pre-BN variance on 32 calib images (seed 42, 640 letterbox). Unlikely useful.
0001: Strongest pair across 16 fusion layers is elan_down2.conv3.0.conv3 inputs 103/114 (r=.923 on 8, .919 on 32). Fold 103 into 114 by uncentered second moment ratio .363429, predicted .339% RMS output change vs 1.65% reverse. Test suppressing their residual disagreement at P5.
0001 smoke unchanged, dev .56663717 (−.00000283 vs rounded baseline), discarded. Residual suppression essentially neutral.
Padding check: up1.conv4 ch294 pad/interior energy ratios 51 and 311 on disjoint 16-image splits. Reducing by 25% moved interior score sum 1123.14 to 1122.95 and pad .0443 to .0446, no padded anchors >=.001 at baseline. Skip.
0002: seed 121, 128 calib images, +2.5% context / −2.5% detail at up2.conv1 increased post-NMS score mass for IoU<.3 by 10.01/192 vs fixed good anchors +2.42/463. Largest effect among four cross-scale input mixes. Test opposite to suppress contextual false positives.
Reverse seed 312, 128 images: low IoU mass −10.92/195 vs fixed good −4.21/533. Possible recall cost (best IoU sum −2.82/824). Smoke .74606.
