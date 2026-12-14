# agent-0 direction: the classification path (p1)

Edit weight values directly, in order of priority:

1. **Class logit biases per scale** (`head.class_convs[i][2].bias`, 3 scales x 80 classes). A
   uniform per-class shift does nothing for AP, but the three scales compete inside each class's
   ranking. Look for classes whose bias differs across scales in ways that do not match how often
   that class appears at that object size in calib labels. Calibrate per (scale, class).
2. **The final 1x1 class conv weights** (`head.class_convs[i][2].weight`, 80 x 128): look at
   per-class weight norms, near-duplicate class rows (confusable classes), dead or saturated
   input channels.
3. **The head's BN and the neck**: scale and shift parameters, BN running statistics against calib
   activations (recompute them with forward passes over calib images, no gradients).

Start by reading the weights and the decoding code, then write down hypotheses in notes.md before
spending evals.
