# p3 agent 2
Baseline .56762. 0001 follows p2 seed 890 P5 ranking and fixed-anchor IoU evidence. 
Neck map: up1 SPP/B4, up2 N4/B3, down1 downsampled P3/N4, down2 downsampled P4/SPP. Each enters conv1. Each conv4 concatenates two raw halves then two sequential processed branches, and each conv2.0 and conv3.0 ends in conv3 joining transformed and bypass inputs. Backbone SPP outside neck.
probe.py: seed 890, groups of 48 calib frames. +2% first group and -2% second, fixed parent top-class post-NMS anchors. Columns summed score changes IoU<.3 and >.7, summed IoU change for >.7. Prefer low-IoU suppression and preserve strong matches.
0001 discarded .56733260 (-.0002874). P2 P5 indication did not transfer.
0002_fusion5 neck.elan_up2.conv4.conv split 128/256 probe n=48 low 2.1986 good -0.0522 IoU -0.1581; first -0.015, second +0.015
0002_fusion5 dev 0.56747, delta -0.00015, discard. No improvement.
0003_fusion1 neck.elan_up1.conv4.conv split 192/384 probe n=96 low 4.1911 good 1.2520 IoU 0.0393; first -0.015, second +0.015
0003_fusion1 dev 0.56737, delta -0.00025, discard. No improvement.
0004_fusion4 neck.elan_up2.conv1.conv split 192/320 probe n=144 low 8.4247 good 2.3991 IoU 0.1044; first -0.012, second +0.012
0004_fusion4 dev 0.56737, delta -0.00025, discard. No improvement.
0005_fusion8 neck.elan_down1.conv1.conv split 96/288 probe n=192 low -0.9636 good -0.0007 IoU 0.0357; first +0.012, second -0.012
0005_fusion8 dev 0.56754, delta -0.00008, discard. No improvement.
0006_fusion2 neck.elan_up1.conv2.0.conv3.conv split 48/96 probe n=240 low -1.2769 good -0.0719 IoU -0.0332; first +0.020, second -0.020
