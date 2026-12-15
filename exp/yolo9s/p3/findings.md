## Wake 7

- 4c5dbf8 blended P3 second anchor BN running mean and variance 1% toward pooled calib moments on 321988b. Dev rose 0.00001 to 0.56855. Another 0.5% mean blend lost that gain.
- On 5ed2227, DFL transfers bdd4a62 and 5892066 lost 0.00010 and 0.00015. On f467de4, neck balance 1f243bd at 2% and 1% lost 0.00002 and 0.00006 despite positive calib averages. Half-strength f91caff lost 0.00003 on 321988b.
- P4 class bias −0.006 (84049cb) gained 0.00001 on 32e93a8. Class-specific P5 calibration remains untested. Budget exhausted.

## Wake 6

- P4 centered box SVD slice [11,13) shrunk 1% gained 0.00003 (122f1a1). Another 0.5% lost 0.00001. Slice [3,4) shrunk 0.2% added a sub-rounding gain (321988b, 0.56854). Calib edge alignment also favored expanding modes 2 and 7 but dev fell.
- On 32e93a8 P3 second anchor BN variance then mean blends of 1% reached 0.56852 (5f4bbee, 5edc64f). First-layer core mean failed to transfer. P5 bias +0.006 barely improved (00b20df). Do the BN gains stack on 321988b?
- Channel 48 attenuation from f91caff lost 0.00005 on 7fbe9f7. Spatial contrast shrink lost 0.00002–0.00006 despite positive calib proxies.

## Wake 5

- P5 offset +0.012 then residual −0.004 each added 0.00001 (fcf537e, 7fbe9f7). Further P3 residual alone cost 0.00004.
- On 7fbe9f7 centered per-side SVD stacked to 0.56851 (+0.00089 over base). P3 tail −6% (7470f0a) and P4 tail +3% (db13ad4) gained 0.00002 and 0.00001. Leading mode −0.2% added 0.00002 P3 (d23d6aa) and 0.00003 P4 (32e93a8). Earlier P3 leading shrink lost 0.00006 on different weights.
- P3 central-region BN mean blend +0.00002 (e1bc526), P4/P5 full means lost 0.00001/0.00003. Compensated elan2.conv2[1] input 48 attenuation +0.00005 (f91caff), neighboring residual and skip probes lost despite calib gains. Do these transfer onto 32e93a8?

## Wake 4

- Agent-0 reached 0.56841 (+0.00079 over base). P5 offset +0.02 gained 0.00003 (8579e7c), sharpening lost 0.00012. P3 mean residual subtraction added 0.00010 and 0.00004 (ee034c7, f467de4). Combining residual subtraction with flatter slopes gained 0.00006 on P4 (e34c944) and 0.00005 on P5 (e208e8f). Repeating P4 more strongly lost 0.00002.
- After ee034c7, centering each side across bins before SVD removes the softmax common shift. P3 tail shrink, P4 tail expansion and P3 leading mode shrink each gained 0.00002 (e69c3e5, 493ca8e, c9c8e70). P5 expansion lost 0.00008. Does this stack with e208e8f?
- On 8579e7c, compensated elan1.conv3 attenuation gained 0.00003 (9c7171f), while b914b65 transfer lost 0.00009. On f467de4 P3 anchor variance blend gained 0.00001 (f42e741), mean blend rounded to zero (14d85f2).
- P5 left transfer onto 8eb2bf3 lost 0.00011 despite bdd4a62's standalone gain. Four single neck slice probes after 1f243bd lost 0.00003–0.00021 despite calib signals.

## Wake 3

- Agent-0 reached 0.56813 (+0.00051 over p3 base). On agent-3's P3 per-side SVD tail reduction (21bd838, +0.00002), subtracting P3 mean-logit residual twice gained +0.00008 and +0.00006 (3d23786, b49b2cc). Centered P4 slope and residual added +0.00002 (5ed2227). Raw P4 residual alone previously lost 0.00008.
- Internal neck balance 705a696 transferred onto 8eb2bf3 for +0.00006 (1f243bd). Seven other fusion probes lost despite calib separation. Does it stack with 5ed2227?
- Agent-5's compensated weak-input attenuation gained +0.00005 on elan2 skip (31f6536), +0.00001 on later conv (5614169). Block output lost 0.00014. Test b914b65 on the leader first.
- Agent-4's P5 second anchor BN variance blend at 8% added +0.00002 (d27638e). Another 10% lost 0.00010. After cd9222b, all six DFL probes lost, including P4 left tilt (-0.00013). Calib split agreement alone did not predict dev gain.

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
