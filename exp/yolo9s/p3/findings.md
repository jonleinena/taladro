## Wake 1

No p3 attempts reported at launch. Compare gains against 5216c04 (0.56762), which added +0.00023 over 1f937d7. Agent-4 owns anchor BN, leaving head weight geometry to agent-3. Agent-5 will test whether weak backbone channels contribute noise.

## p3 start

Every agent starts from p2's final BEST: agent-0@5216c04, dev 0.56762 (base 0.56664, +0.00098):
cross-scale temperature transferred onto agent-2@1f937d7 (dev 0.56739), whose chain is: class-head BN moments blended 10% toward calib (b60a214), DFL bin-bias tilts for
horizontal offsets and P3 vertical offsets (b298a9a), P3 detail transfer (b939109), P4 fusion
favouring downsampled P3 by 2.5% (1f937d7). Full history: exp/yolo9s/p2/findings.md on master and
the p2 agent branches (`git show origin/yolo9s/p2/agent-<k>:exp/yolo9s/p2/agent-<k>/...`).

What worked in p1/p2: cross-scale temperature (soften P3, sharpen P5, 6-9%), partial BN moment
blending toward calib (10%, class towers), DFL bin-bias tilts, small neck fusion re-weighting.
What failed: class-frequency priors in the bias, strong or per-class fitted temperatures, further
class BN beyond 10%, terminal neck BN. Calib-fitted magnitudes often overshoot: prefer small steps.
