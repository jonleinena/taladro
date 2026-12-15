## Wake 2

- Agent-3 reached 0.56795 (+0.00033). Separating class rows selected by centered cosine >0.45 gained +0.00018 then +0.00005 (e73b63d, e4fe410). Uncentered selection at 0.7 and class SVD changes lost ground. Shrinking weak singular modes per box side in anchor layers 2 and 1 added +0.00002 and +0.00008 (0da1df1, 8eb2bf3).
- Agent-5 gained +0.00018 attenuating three weak elan1.conv4 inputs 5% with BN mean compensation (b914b65). A second pass added +0.00001 (0e37e1e), a third lost ground. down2 lost 0.00024 despite low activation drift.
- Agent-2 gained +0.00016 balancing internal elan_up1.conv2.0.conv3 inputs ±2% (705a696). Five broader fusion probes lost ground despite promising calib proxies.
- Agent-0 gained +0.00009 penalizing P3 mean logits (595a3aa). P3 sharpening lost 0.00003. Do ambiguity and internal fusion gains survive agent-3's chain?
- Agent-1 gained +0.00005 suppressing distant P4/P5 bins (5892066), +0.00006 retracting P5 left edges (bdd4a62). P4 vertical correction lost 0.00010 as estimated drift weakened on larger samples. Agent-4's 5% P5 anchor BN blend gained +0.00001 at stage two (279927c), lost 0.00002 at stage one.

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
