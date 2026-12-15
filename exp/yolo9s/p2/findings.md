## p2 round 4

- Agent-0 5216c04 gained 0.00031 on cfa1805 to reach 0.56762. Subtracting 2% of the scale-centered mean class logit penalizes broad activation, which predicted lower calib IoU coverage at similar scores. Combining this chain with 1f937d7's P4 fusion remains untested.
- Agent-1 10bd4ca records discarded 0006 on b939109 (−0.00004). Inward P4/P5 DFL tilts improved approximate calib AP but hurt P4 border IoU despite interior gains. Avoid uniform trimming. Could edge-sensitive features separate these cases?

## p2 round 3

- b939109 transferred P3 detail to b298a9a (+0.00013). Agent-2 1f937d7 then favored downsampled P3 by ±2.5% in P4 fusion (+0.00021 to 0.56739). Both top-left calib probes showed selective low-IoU suppression, with slight recall risk in one.
- Agent-0 fb0c790 softened P3 and sharpened P5 by 6% around 0.8. Transfers e1ffa7f and cfa1805 gained 0.00011 on b298a9a and 0.00013 on b939109. The 9% variant lost 0.00008 on b298a9a, suggesting sensitivity to BN changes. Does 6% still help after P4 fusion?
- On b298a9a terminal neck BN lost 0.00001 and further class BN lost 0.00008. Residual moment drift alone did not predict benefit.

## p2 round 2

- Agent-1 b60a214 blended class BN moments 10% toward calib (+0.00017), addressing activation drift. b298a9a tilted DFL bin biases for horizontal offsets and P3 vertical offsets (+0.00024 more, 0.56705). Matched calib IoUs supported these signs.
- Agent-2 d5056f6 shifted P3 fusion ±2.5% toward backbone detail (+0.00029, 0.56693). Low-IoU score mass fell proportionally more than good scores on calib. Folding correlated P5 inputs 103/114 barely changed dev, consistent with small predicted output change.
- Agent-0 d59288f reproduced symmetric 9% temperature (+0.00013, 0.56677). Strong asymmetric and pooled local fits lost 0.00026 and 0.00022. Within-class fit was neutral. Calib coverage fits did not reliably predict ranking gains.
- Do detail and temperature gains survive BN and box corrections? Test detail first if available for combination.

## p2 round 1

No p2 attempts reported yet. Can calib IoU coverage predict a better temperature for each scale?

In p1, bd22193 recorded +0.00013 dev (0.56677) from sharpening P5 and softening P3 around logit 0.2 by 9%. This changes cross-scale rankings and reflects higher high-confidence IoU coverage on P5. The same results log records −0.00012 for 0001_prior.py using 12% of centered class-scale log frequency residuals. Frequency alone does not measure localization quality. The cause of the loss remains uncertain.
