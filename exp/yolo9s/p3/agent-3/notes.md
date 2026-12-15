# Head geometry
Starting dev 0.56762. Readout singular ranges 13.57–0.28, 15.24–0.26, 16.08–0.34. Mean cosine .30/.32/.30, 16/10/2 pairs above .70. Smooth tails suggest gradual shrinkage, large shared mode suggests isolating foreground from class evidence. DFL grouped outputs need independent per-side decompositions.
* 0001_tail.py Shrink weakest fifth of class readout modes 10% to suppress noise. 0.56745 (-0.00017) No gain on this parent, avoid increasing this step.
* 0002_pairs.py Adjust class contrast +4.0% for cosine above 0.7, centered=False, targeting confusion. 0.56742 (-0.00020) No gain on this parent, avoid increasing this step.
* 0003_spectrum.py class layer 2 scales 012 adjust tail modes by +5.0% to balance detail and shared signal. 0.56758 (-0.00004) No gain on this parent, avoid increasing this step.
* 0004_spectrum.py class layer 2 scales 012 adjust top modes by +1.5% to balance detail and shared signal. 0.56734 (-0.00028) No gain on this parent, avoid increasing this step.
* 0005_pairs.py Adjust class contrast +2.5% for cosine above 0.45, centered=True, targeting confusion. 0.56780 (+0.00018) Improved ranking or localization, keep.
* 0006_pairs.py Adjust class contrast +1.5% for cosine above 0.45, centered=True, targeting confusion. 0.56785 (+0.00005) Improved ranking or localization, keep.
* 0007_spectrum.py class layer 2 scales 012 adjust top modes by -1.0% to balance detail and shared signal. 0.56784 (-0.00001) No gain on this parent, avoid increasing this step.
* 0008_spectrum.py anchor layer 2 scales 012 adjust tail modes by -4.0% to balance detail and shared signal. 0.56787 (+0.00002) Improved ranking or localization, keep.
* 0009_spectrum.py anchor layer 1 scales 012 adjust tail modes by -5.0% to balance detail and shared signal. 0.56795 (+0.00008) Improved ranking or localization, keep.
* 0010_spectrum.py class layer 1 scales 012 adjust tail modes by -4.0% to balance detail and shared signal. 0.56795 (-0.00000) No gain on this parent, avoid increasing this step.
* 0011_spectrum.py anchor layer 0 scales 012 adjust tail modes by -2.5% to balance detail and shared signal. 0.56789 (-0.00006) No gain on this parent, avoid increasing this step.
* 0012_spectrum.py anchor layer 1 scales 012 adjust tail modes by -5.0% to balance detail and shared signal. 0.56776 (-0.00019) No gain on this parent, avoid increasing this step.
* 0013_spectrum.py anchor layer 2 scales 012 adjust half modes by -1.5% to balance detail and shared signal. 0.56771 (-0.00024) No gain on this parent, avoid increasing this step.
* 0014_spectrum.py class layer 0 scales 012 adjust tail modes by -2.0% to balance detail and shared signal. 0.56777 (-0.00018) No gain on this parent, avoid increasing this step.
* 0015_pairs.py Adjust class contrast +1.0% for cosine above 0.45, centered=True, targeting confusion. 0.56793 (-0.00002) No gain on this parent, avoid increasing this step.
* 0016_spectrum.py anchor layer 1 scales 0 adjust tail modes by -1.5% to balance detail and shared signal. 0.56794 (-0.00001) No gain on this parent, avoid increasing this step.
* 0017_spectrum.py anchor layer 2 scales 0 adjust tail modes by -12.0% to balance detail and shared signal. 0.56797 (+0.00002) Improved ranking or localization, keep.
* 0018_spectrum.py anchor layer 1 scales 1 adjust tail modes by -1.5% to balance detail and shared signal. 0.56797 (-0.00000) No gain on this parent, avoid increasing this step.
* 0019_spectrum.py anchor layer 1 scales 2 adjust tail modes by -1.5% to balance detail and shared signal. 0.56792 (-0.00005) No gain on this parent, avoid increasing this step.
* 0020_spectrum.py anchor layer 2 scales 1 adjust tail modes by -3.0% to balance detail and shared signal. 0.56793 (-0.00004) No gain on this parent, avoid increasing this step.
Layer 1 tail energy P3 ~4.1%, P4 ~4.7%, P5 ~5.2%. Layer 2 P3 tails only 0.016–0.055% per side, supporting larger shrink there. Layer 1 additional shrink exhausted.
* 0021_spectrum.py anchor layer 2 scales 0 adjust two modes by -50.0% to balance detail and shared signal. 0.56796 (-0.00001) No gain on this parent, avoid increasing this step.
* 0022_spectrum.py anchor layer 2 scales 0 adjust tail modes by -10.0% to balance detail and shared signal. 0.56795 (-0.00002) No gain on this parent, avoid increasing this step.
* 0023_spectrum.py anchor layer 2 scales 2 adjust tail modes by -2.0% to balance detail and shared signal. 0.56791 (-0.00006) No gain on this parent, avoid increasing this step.
* 0024_spectrum.py anchor layer 2 scales 12 adjust last modes by -50.0% to balance detail and shared signal. 0.56789 (-0.00008) No gain on this parent, avoid increasing this step.
* 0025_spectrum.py anchor layer 1 scales 0 adjust two modes by -2.5% to balance detail and shared signal. 0.56796 (-0.00001) No gain on this parent, avoid increasing this step.
Adopted agent-0 ee034c7 0.56826 retaining our five edits and adding confidence calibration. Test SVD excluding DFL common offset.
* 0026_center.py P3 box centered SVD modes 11,15 by -6.0%, excluding softmax null direction. 0.56828 (+0.00002) Improved ranking or localization, keep.
* 0027_center.py P4 box centered SVD modes 11,15 by +3.0%, excluding softmax null direction. 0.56830 (+0.00002) Improved ranking or localization, keep.
* 0028_center.py P5 box centered SVD modes 11,15 by +2.0%, excluding softmax null direction. 0.56822 (-0.00008) No gain on this parent, avoid increasing this step.
* 0029_center.py P3 box centered SVD modes 0,1 by +0.2%, excluding softmax null direction. 0.56830 (-0.00000) No gain on this parent, avoid increasing this step.
* 0030_center.py P3 box centered SVD modes 0,1 by -0.2%, excluding softmax null direction. 0.56832 (+0.00002) Improved ranking or localization, keep.
* 0031_center.py P3 box centered SVD modes 11,15 by -4.0%, excluding softmax null direction. 0.56830 (-0.00002) No gain on this parent, avoid increasing this step.
* 0032_center.py P4 box centered SVD modes 11,15 by +2.0%, excluding softmax null direction. 0.56826 (-0.00006) No gain on this parent, avoid increasing this step.
* 0033_center.py P3 box centered SVD modes 0,1 by -0.2%, excluding softmax null direction. 0.56826 (-0.00006) No gain on this parent, avoid increasing this step.
* 0034_center.py P4 box centered SVD modes 0,1 by -0.2%, excluding softmax null direction. 0.56834 (+0.00002) Improved ranking or localization, keep.
* 0035_center.py P5 box centered SVD modes 0,1 by -0.1%, excluding softmax null direction. 0.56833 (-0.00001) No gain on this parent, avoid increasing this step.
Adopted 7fbe9f7 0.56843. Retesting 26,27,30,34 separately after confidence changes.
* 0036_center.py P3 box centered SVD modes 11,15 by -6.0%, excluding softmax null direction. 0.56845 (+0.00002) Improved ranking or localization, keep.
* 0037_center.py P4 box centered SVD modes 11,15 by +3.0%, excluding softmax null direction. 0.56846 (+0.00001) Improved ranking or localization, keep.
* 0038_center.py P3 box centered SVD modes 0,1 by -0.2%, excluding softmax null direction. 0.56848 (+0.00002) Improved ranking or localization, keep.
* 0039_center.py P4 box centered SVD modes 0,1 by -0.2%, excluding softmax null direction. 0.56851 (+0.00003) Improved ranking or localization, keep.
* 0040_center.py P3 box centered SVD modes 1,2 by -0.2%, excluding softmax null direction. 0.56848 (-0.00003) No gain on this parent, avoid increasing this step.
* 0041_center.py P4 box centered SVD modes 1,2 by -0.2%, excluding softmax null direction. 0.56849 (-0.00002) No gain on this parent, avoid increasing this step.
* 0042_center.py P4 box centered SVD modes 0,1 by -0.1%, excluding softmax null direction. 0.56849 (-0.00002) No gain on this parent, avoid increasing this step.
* 0043_center.py P3 box centered SVD modes 2,4 by -0.1%, excluding softmax null direction. 0.56850 (-0.00001) No gain on this parent, avoid increasing this step.
* 0044_center.py P3 box centered SVD modes 11,15 by -3.0%, excluding softmax null direction. 0.56848 (-0.00003) No gain on this parent, avoid increasing this step.
* 0045_center.py P4 box centered SVD modes 2,3 by +0.2%, excluding softmax null direction. 0.56849 (-0.00002) No gain on this parent, avoid increasing this step.
* 0046_center.py P4 box centered SVD modes 7,8 by +0.4%, excluding softmax null direction. 0.56843 (-0.00008) No gain on this parent, avoid increasing this step.
* 0047_center.py P4 box centered SVD modes 11,13 by -1.0%, excluding softmax null direction. 0.56854 (+0.00003) Improved ranking or localization, keep.
Calib probe on 32e93a8: match confidence >.25 predictions to best IoU >.55 ignoring class, score signed edge motion vs clipped target. At 3000 images both splits favor P4 modes 2/7 up (failed), 11/12 down (kept). P3 mode 6 down consistent. Proxy is not AP.
* 0048_center.py P4 box centered SVD modes 11,13 by -0.5%, excluding softmax null direction. 0.56853 (-0.00001) No gain on this parent, avoid increasing this step.
* 0049_center.py P3 box centered SVD modes 6,7 by -0.4%, excluding softmax null direction. 0.56851 (-0.00003) No gain on this parent, avoid increasing this step.
* 0050_center.py P4 box centered SVD modes 3,4 by -0.2%, excluding softmax null direction. 0.56854 (+0.00000) No gain on this parent, avoid increasing this step.
* 0051_center.py P4 box centered SVD modes 5,6 by -0.2%, excluding softmax null direction. 0.56854 (-0.00000) No gain on this parent, avoid increasing this step.
* 0052_center.py P3 box centered SVD modes 11,12 by +1.5%, excluding softmax null direction. 0.56852 (-0.00002) No gain on this parent, avoid increasing this step.
* 0053_center.py P4 box centered SVD modes 11,12 by -0.2%, excluding softmax null direction. 0.56854 (-0.00000) No gain on this parent, avoid increasing this step.
