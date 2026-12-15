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
0.56762 +0.00031 keep Supports this direction locally.
0009_specific 5216c04 kept .56761542 (+.00030474 exact), AP50 .74408050. Last job pushed spend to .6113/.60. Round 3 news seen during dev. Agent-2 1f937d7 now behind, so test P4 combination on CPU in reverse order (disjoint weights). No further GPU calls while capped.
800 images, 12707 detections drift.py: class BN on b298a9a vs base logit delta slopes .0092/.006/.0081, intercepts -.0378/-.0336/-.0724. Main difference is P5 suppression, limited temperature change.

## End of p2

Final parent 5216c04 (ed74c69a5f8e), dev 0.56761542 vs 0.56663924 (+0.00097618). 9 attempts, 5 kept. To reconstruct use agent-1 b939109 then 0008 and 0009 only. Earlier kept experiments were superseded by adoptions.

At the 5200-image checkpoint, base score >.75 coverage P3/P4/P5 .798/.863/.917. Broad score bins confound score distribution with quality. The initial quality.py proxy also uses one greedy match at .50 across all thresholds. For the specificity hypothesis probe.py tracks matches separately by threshold. Both use noncrowd only, truncated scores and approximate matching.

On cfa1805 after excluding the first 150 hypothesis images, stability.py found 25959 detections on 1300 more calib images. Within scale, class and quarter-logit bins controlling remaining linear score variation, mean logit coefficient on coverage was -.00491 (image-cluster SE .00082), -.00400 excluding person. By scale -.00526/-.00542/-.00067, last SE .00237. Strongest evidence on P3 and P4. These are associations. Exact 0009 update is z' = z - .02*(mean(z) - center) for centers -17/-18/-19, so same-anchor class ordering stays fixed while detections reorder.

Before round 4 closure, pairprobe.py checked 1f937d7 P4 fusion on 5216c04, CPU calib seed 206, 450 images. Low-IoU (<.3) score mass changed -1.588/720.071, good (>=.5) +1.713/1678.59. GT coverage counts at .5/.75 changed 0/-2 of 3318. Consistent with selective suppression, no clear recall change. Combination remains unverified on dev. Round 4 closed all evaluations. Stopped CPU probes at last checkpoints, no more GPU jobs.
