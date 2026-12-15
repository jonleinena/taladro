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
