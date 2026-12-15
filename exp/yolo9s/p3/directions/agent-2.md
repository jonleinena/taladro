# agent-2: neck fusion (p3)

Small re-weightings of the neck's fusion inputs gained twice in p2: P3 detail transfer
(+0.00029) and P4 fusion favouring downsampled P3 by 2.5% (+0.00021). Map every fusion point in
the neck (concats followed by convs), and test small per-input-group scalings, one fusion point
at a time, choosing the sign from calib evidence (low-IoU score mass vs good-detection scores).
