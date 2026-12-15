# agent-3: weight structure in the head (p3, unexplored)

Nobody has tried these yet:
1. Low-rank structure: SVD of the head convs' weights; does truncating or shrinking the smallest
   singular values (denoising) help? Compare spectra across the three scales.
2. Class conv row geometry (`head.class_convs[i][2].weight`, 80 x 128): confusable class pairs
   (cat/dog rows have cosine 0.78-0.83); try separating them slightly along their difference.
3. Anchor-tower BN moments toward calib (only the class towers were blended in p2: 10% worked,
   more did not).
