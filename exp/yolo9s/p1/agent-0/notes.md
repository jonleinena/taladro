Base 0.56664. Decoder concatenates sigmoid rankings across strides. Calib noncrowd longest resized side split at 72/165 gives 378k/211k/226k instances. Bias correlations with log counts .80/.82/.85. Test partial correction toward log counts after removing scale and class means. Next test relative localization quality (small objects likely overranked at high IoU), then class row geometry and BN. Row norms rise 2.94 to 3.12.
0001 0.566523 discard. Raw size priors add noise. At 300 calib images high confidence >.75 mean threshold coverage .783/.868/.922, middle .55-.75 similar. Try scale temperature around .55. Final row avg cosine .30-.32, cat/dog .78-.83. Common row norm 1.64-1.73 suggests shared foreground signal. Test changing common component, separating close pairs and moderating row norm dispersion. Second BN max gamma 13.7/26.9/27.6 suggests sensitivity to outliers.
0002_temperature Sharpen P5 relative to P3 around logit .2 based on calib IoU coverage (0.09)
0.56677 +0.00013 keep Supports this direction locally.
0003_temperature Sharpen P5 relative to P3 around logit .2 based on calib IoU coverage extend
600-image coverage at >.75 score .790/.868/.917. At .35-.55 it was .391/.373/.293. Supports temperature more than constant shift. BN analysis on 128 base calib images shows final class BN input standard deviation median relative to stored 1.064/1.061/1.104, RMS mean shifts .155/.148/.188 sigma. Test modest interpolation to avoid compounding shifts in downstream layers.
0.56632 -0.00045 discard No gain at this strength on current parent.
0004_scale Favor finer levels for stronger midrange precision (0.12)
0.56628 -0.00049 discard No gain at this strength on current parent.
0005_scale Favor finer levels for stronger midrange precision reverse
0.56678 +0.00001 keep Supports this direction locally.
0006_common Reduce shared row contribution to favor class specificity (0.035)
0.56760 +0.00082 keep Supports this direction locally.
0007_common Reduce shared row contribution to favor class specificity extend
0.56793 +0.00033 keep Supports this direction locally.
0008_contrast Separate highly aligned class rows by cosine weighted differences (0.12)
0003-5 stronger slope failed, opposite constant shift (P5 +.12) barely helped. 0006-7 reducing the row mean by 3.5% then 2.275% gave +.00115 combined. This suggests shared class evidence is overweighted. Test further reduction and level-specific effects after the pair and norm experiments.
0.56793 -0.00000 discard No gain at this strength on current parent.
0009_contrast Separate highly aligned class rows by cosine weighted differences reverse
0.56767 -0.00026 discard No gain at this strength on current parent.
0010_norm Shrink class row norm variation across levels around logit zero (0.45)
0.56766 -0.00027 discard No gain at this strength on current parent.
0011_norm Shrink class row norm variation across levels around logit zero reverse
0.56788 -0.00005 discard No gain at this strength on current parent.
0012_common_more Further attenuate shared class row by 0.05
0.56755 -0.00038 discard No gain at this strength on current parent.
0013_common_refine Try smaller shared attenuation 0.0167
0.56796 +0.00003 keep Supports this direction locally.
0014_common_scale Attenuate shared component more on coarse levels with larger BN spread (0.018)
0.56716 -0.00080 discard No gain at this strength on current parent.
0015_common_scale Attenuate shared component more on coarse levels with larger BN spread reverse
0.56788 -0.00008 discard No gain at this strength on current parent.
0016_bn_moments Blend head.class_convs BN moments toward 160 calib images by 0.18
0.56738 -0.00058 discard No gain at this strength on current parent.
0017_bn_reverse Counteract excess activation spread by reversing Blend head.class_convs BN moments toward 160 calib images by 0.18
0.56778 -0.00018 discard No gain at this strength on current parent.
0018_bn_mean Blend head.class_convs BN mean toward 160 calib images by 0.18
0.56771 -0.00025 discard No gain at this strength on current parent.
0019_bn_variance Blend head.class_convs BN variance toward 160 calib images by 0.18
0.56767 -0.00029 discard No gain at this strength on current parent.
0020_bn_moments Blend neck BN moments toward 160 calib images by 0.04
0.56743 -0.00053 discard No gain at this strength on current parent.
0021_bn_reverse Counteract excess activation spread by reversing Blend neck BN moments toward 160 calib images by 0.04
0.56665 -0.00131 discard No gain at this strength on current parent.

Run summary
21 dev attempts, 5 kept. Base .56664 to .56796 (+.00132). Replay 0002, 0005, 0006, 0007, 0013 in order. Most gain (+.00118 rounded) came from subtracting about 7.3% cumulatively of each tower's mean classifier row after scale calibration. Class contrast and norm edits failed in both directions. Head moment changes failed individually and together. Neck shifts in either direction were harmful despite measurable differences in activation statistics. These are dev-only comparisons on successive parents.
