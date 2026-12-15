Base .56664. P1 high score threshold coverage .783/.868/.922 vs similar middle. At score .85 sigmoid slope .127, gap implies ~1.1 logits over ~1.53 from .2 pivot. Shrink to 40% for sampling noise, score saturation and within-bin score differences. Use asymmetric ~.16/.12.
0001_coverage Asymmetric scale temperatures from high-score IoU coverage around logit .2
0.56638 -0.00026 discard No gain at this strength on current parent.
400 images 6621 predictions. Within half-logit bins residual intercept/slope P3 .001/-.027 P4 -.021/.049 P5 -.010/-.002. Strong correction overstepped. Test rounded local fit.
0002_local Match scale-specific coverage residuals in half-logit bins
0.56642 -0.00022 discard No gain at this strength on current parent.
Local pooled fit failed. Class-conditioned comparison avoids differing class mix. 22 classes meet information cutoff at 14670 detections.
0003_classfit Shrink within-class IoU coverage corrections for scales competing at similar scores
0.56664 -0.00000 discard No gain at this strength on current parent.
0003 actual delta -0.0000032. At 1300 images P3 vs P5 coverage .394/.326 near .45 and .620/.687 near .65, implies pivot .55. Reproduce p1 symmetric 9% as parent for further residuals.
0004_temperature cached keep .56677494 d59288f (+.000135 vs rounded baseline).
rank.py fixed-match proxy (observed TP denominator), favors 6% pivot .8 by 270 millionths vs parent, +76 high IoU.
0005_rank Move to 6 percent around .8 from fixed-match class AP proxy
0.56678 +0.00001 keep Supports this direction locally.
0005 .566782804 keep (+.00000786 exact). Round 2 master requests leader adoption and d59288f replay. Read agent-1 BN + DFL notes and code.
0006 replay d59288f on b298a9a .56697349 discard (-.00007946 exact). Test milder successful 0005 net transform, since changed BN may already sharpen scores.
0007_mild Transfer net 6 percent calibration from fb0c790 onto BN and DFL parent
0.56716 +0.00011 keep Supports this direction locally.
0007 mild keep e1ffa7f .567155806 (+.000103 exact). drift.py 100 images: BN shifts slope .008/.005/.008, intercept -.037/-.034/-.067. Agent-1 b939109 added detail; read notes and edit. Transfer successful mild edit.
0008 combined cfa1805 keep .567310676 (+.000128505 exact over b939109). Combined class BN, DFL sides, detail and mild temperature. P3 logit .94z+.048; P5 1.06z-.048. P4 unchanged.
New hypothesis: at fixed level, class, quarter-logit and after residualizing logit, higher mean logit implies ambiguity. First 150 images 2923 boxes coefficient -.00576 coverage/logit, image-cluster SE .00273. Dampen by .02 (~half predicted adjustment), center around near-zero-score logit mean per level.
0009_specific Penalize broad class activation at fixed score using mean class logit residual
