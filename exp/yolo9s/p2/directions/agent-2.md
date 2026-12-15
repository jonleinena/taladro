# Agent 2 — convolution weight analysis

First inspect singular spectra of neck fusion 1x1 convolutions on CPU. Look for a separated tail of weak modes and check their contribution on a small calib sample. If supported, lightly attenuate that tail in one layer, preserving shape and dominant modes. Weak directions may amplify noise from redundant inputs across scales. Record the evidence and layer choice before eval.

If spectra show no clear separation, look for nearly redundant input channels and test a small compensated pruning edit using calib correlations. Avoid broad pruning, repeated blind strength sweeps, BN edits and head calibration. Agents 0 and 1 cover the heads and BN.
