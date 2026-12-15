# Anchor tower BN moments

First compare stored and observed BN input moments by scale in head.anchor_convs using representative calib images and inference preprocessing. Try a 5% blend toward pooled moments on the stage with the clearest consistent mismatch. Class tower blending helped in p2 (b60a214), and a mismatch here could distort box distances. Isolate scales if useful. Avoid class and neck BN, final DFL logits and full moment replacement.
