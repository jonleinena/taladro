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
0006_fusion2 dev 0.56778, delta +0.00016, keep. Transferred.
0007_fusion10 neck.elan_down1.conv2.0.conv3.conv split 48/96 probe n=288 low 1.7411 good 0.7654 IoU 0.0447; first -0.020, second +0.020
0007_fusion10 dev 0.56725, delta -0.00053, discard. No improvement.
0008_fusion11 neck.elan_down1.conv3.0.conv3.conv split 48/96 probe n=336 low 0.1209 good 1.1776 IoU -0.0074; first +0.020, second -0.020
0008_fusion11 dev 0.56758, delta -0.00020, discard. No improvement.
0009_fusion0 neck.elan_up1.conv1.conv split 256/448 probe n=384 low 0.0420 good 0.2083 IoU -0.1765; first -0.010, second +0.010
0009_fusion0 dev 0.56742, delta -0.00036, discard. No improvement.
0010_fusion3 neck.elan_up1.conv3.0.conv3.conv split 48/96 probe n=384 low 0.2841 good 0.0402 IoU 0.0023; first -0.020, second +0.020
0010_fusion3 dev 0.56740, delta -0.00038, discard. No improvement.
0011_fusion6 neck.elan_up2.conv2.0.conv3.conv split 32/64 probe n=384 low -4.1897 good -2.9162 IoU -0.3575; first +0.012, second -0.012
0011_fusion6 dev 0.56758, delta -0.00020, discard. No improvement.
0012_fusion7 neck.elan_up2.conv3.0.conv3.conv split 32/64 probe n=384 low 4.9858 good 4.6314 IoU -0.0739; first -0.012, second +0.012
0012_fusion7 dev 0.56761, delta -0.00017, discard. No improvement.
0013_fusion9 neck.elan_down1.conv4.conv split 192/384 probe n=384 low -2.6954 good -6.1880 IoU -0.2322; first -0.012, second +0.012
0013_fusion9 dev 0.56751, delta -0.00027, discard. No improvement.
0014_fusion13 neck.elan_down2.conv4.conv split 256/512 probe n=384 low -0.6171 good -1.4411 IoU -0.0112; first +0.015, second -0.015
0014_fusion13 dev 0.56769, delta -0.00009, discard. No improvement.
0015_fusion14 neck.elan_down2.conv2.0.conv3.conv split 64/128 probe n=384 low 0.9001 good 1.0283 IoU -0.0043; first -0.015, second +0.015
0015_fusion14 dev 0.56770, delta -0.00008, discard. No improvement.
Adopted agent-3 8eb2bf3 .56795. Test 705a696 alone. Single probes seed 1703 on 705a696 before adoption.
0016_fusion2 neck.elan_up1.conv2.0.conv3.conv split 48/96 probe n=384 low -1.8615 good -0.1553 IoU -0.0046; first +0.020, second -0.020
0016_fusion2 dev 0.56801, delta +0.00006, keep. Transferred.
0017_single7 neck.elan_up1.conv2.0.conv3.conv slice 48:96 probe n=144 low 0.8199 good 0.2078 IoU -0.0438; change -0.010
0017_single7 dev 0.56798, delta -0.00003, discard. No improvement.
0018_single8 neck.elan_up1.conv3.0.conv3.conv slice 0:48 probe n=144 low 0.4753 good 0.1707 IoU -0.0844; change -0.015
0018_single8 dev 0.56780, delta -0.00021, discard. No improvement.
0019_single17 neck.elan_up2.conv2.0.conv3.conv slice 32:64 probe n=192 low 4.0198 good 1.3759 IoU -1.1074; change -0.010
0019_single17 dev 0.56784, delta -0.00017, discard. No improvement.
0020_single19 neck.elan_up2.conv3.0.conv3.conv slice 32:64 probe n=192 low 0.6761 good 0.1865 IoU -0.1331; change -0.015
0020_single19 dev 0.56791, delta -0.00010, discard. No improvement.
0021_fusion2 neck.elan_up1.conv2.0.conv3.conv split 48/96 probe n=384 low -1.8615 good -0.1553 IoU -0.0046; first +0.020, second -0.020
0021_fusion2 dev 0.56834, delta -0.00002, discard. No improvement.
Adopted agent-0 f467de4 .56836. 0021 full transfer narrowly missed, test reduced step after P3/P4 calibration.
0022_fusion2 neck.elan_up1.conv2.0.conv3.conv split 48/96 probe n=384 low -1.8615 good -0.1553 IoU -0.0046; first +0.010, second -0.010
0022_fusion2 dev 0.56830, delta -0.00006, discard. No improvement.
check.py on 1f243bd seed 2789 6x200 calib images. Mean COCO AP deltas single groups 26/28/29/36/38 = -.000107/-.000083/-.000050/-.000046/-.000171. Skip all.
steps.py f467de4 seed 3791 6x400 calib images: mean AP delta +.000077/.000113/.000118/.000146 at .5/1/1.5/2%, respectively. Positive in 4/4/4/5 groups, yet both tested sizes lost dev. Test BN compensation to isolate branch balance from output drift.
