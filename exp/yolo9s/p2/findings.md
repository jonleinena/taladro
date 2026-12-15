## p2 round 1

No p2 attempts reported yet. Can calib IoU coverage predict a better temperature for each scale?

In p1, bd22193 recorded +0.00013 dev (0.56677) from sharpening P5 and softening P3 around logit 0.2 by 9%. This changes cross-scale rankings and reflects higher high-confidence IoU coverage on P5. The same results log records −0.00012 for 0001_prior.py using 12% of centered class-scale log frequency residuals. Frequency alone does not measure localization quality. The cause of the loss remains uncertain.
