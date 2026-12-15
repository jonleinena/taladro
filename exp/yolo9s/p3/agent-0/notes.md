Parent ed74c69a = 5216c04. P2 notes and edit show specificity adjustment in place, P4 fusion absent despite summary. P2 conditional coverage slope P5 -.00067 vs -.0053 elsewhere. Undo half P5 penalty with inverse factor .01/.98.
0001_large.py 0.56764 +0.00002 keep Halve P5 mean-logit penalty because large objects had weak ambiguity association
0001 exact +.000021. Initial 300 calib proxy weakly favors P3 down, P4 up and P4 softening. Test half size offsets and pivot .8. P5 reversal helped so check remainder.
0002_low.py 0.56760 -0.00004 discard P3 low calibration: logit slope delta 0.0, offset -0.02, mean residual coefficient 0.0
0003_middle.py 0.56757 -0.00007 discard P4 middle calibration: logit slope delta 0.0, offset 0.02, mean residual coefficient 0.0
0004_soften.py 0.56751 -0.00013 discard P4 soften calibration: logit slope delta -0.025, offset 0.02, mean residual coefficient 0.0
0005_restore.py 0.56762 -0.00002 discard P5 restore calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient 0.010101
0002–5: early proxy failed on P3/P4. P5 intermediate penalty beats both extremes. 1800 images favor P5 +.04 offset (+141 micro proxy), slope +4% (+93), P3 sharpen (+108), additional P3 ambiguity penalty (+51). Try smaller steps.
0006_boost.py 0.56765 +0.00001 keep P5 boost calibration: logit slope delta 0.0, offset 0.02, mean residual coefficient 0.0
0007_sharpen.py 0.56766 +0.00001 keep P5 sharpen calibration: logit slope delta 0.02, offset -0.016, mean residual coefficient 0.0
0008_detail.py 0.56763 -0.00003 discard P3 detail calibration: logit slope delta 0.015, offset -0.012, mean residual coefficient 0.0
0009_ambiguity.py 0.56775 +0.00009 keep P3 ambiguity calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.008
0006/7 P5 +.02 and 2% sharper around .8 helped. 0008 P3 sharpening failed. 0009 strongest. 3150 images residual.py within class/score residual coverage per logit P3 -.00159 (.00037), P4 -.00169 (.00066), P5 -.00207 (.00123). More negative below -1, near zero above +1. Try stronger penalty, compensating predicted slope shrinkage for P4 and small P5.
0010_specific.py 0.56767 -0.00008 discard P4 specific calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.01
0011_extra.py 0.56779 +0.00004 keep P3 extra calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.009
0012_centered.py 0.56782 +0.00003 keep P4 centered calibration: logit slope delta -0.005, offset -0.002, mean residual coefficient -0.008
0013_weak.py 0.56782 +0.00000 keep P5 weak calibration: logit slope delta -0.002, offset 0.001, mean residual coefficient -0.004
0010 raw P4 failed, 0011 additional P3 and 0012 slope-compensated P4 helped. 0013 tiny +.00000392 exact. 6000 calib residuals most negative at -1 to 1. Wake 2 read agent-3 notes and edits (centered separation + grouped SVD). Transfer 595a3aa first, then larger P3, centered P4 and corrected P5.
0014_transfer.py 0.56805 +0.00008 keep P3 transfer calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.008
0015_extra.py 0.56811 +0.00006 keep P3 extra calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.009
0016_centered.py 0.56813 +0.00002 keep P4 centered calibration: logit slope delta -0.005, offset -0.002, mean residual coefficient -0.008
0017_large.py 0.56812 -0.00001 discard P5 large calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient 0.010204000000000001
0014–16 transfer successful on agent-3@471b9cdc (+.00016). P5 reversal failed. Retest successful P5 offset and slope separately, extend P3 and P4 in smaller steps based on persistent residual.
0018_boost.py 0.56816 +0.00003 keep P5 boost calibration: logit slope delta 0.0, offset 0.02, mean residual coefficient 0.0
0019_sharpen.py 0.56804 -0.00012 discard P5 sharpen calibration: logit slope delta 0.02, offset -0.016, mean residual coefficient 0.0
0020_focus.py 0.56826 +0.00010 keep P3 focus calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.007
0021_balanced.py 0.56832 +0.00006 keep P4 balanced calibration: logit slope delta -0.004, offset -0.002, mean residual coefficient -0.006
0018–21 P5 offset helped, sharpening failed strongly. Still increasing P3/P4 penalty helps. Extend by comparable increments, test slope-controlled P5 penalty as residual negative near decision boundary.
0022_specific.py 0.56836 +0.00004 keep P3 specific calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.008
0023_medium.py 0.56834 -0.00002 discard P4 medium calibration: logit slope delta -0.005, offset -0.002, mean residual coefficient -0.008
0024_big.py 0.56841 +0.00005 keep P5 big calibration: logit slope delta -0.005, offset 0.001, mean residual coefficient -0.008
0025_suppress.py 0.56836 -0.00005 discard P3 suppress calibration: logit slope delta -0.002, offset 0.002, mean residual coefficient -0.006
0022 P3 kept, 0023 P4 overshot, 0024 P5 centered kept, 0025 P3 compensated failed. Check another P5 step, half P4 step, P3 raw and pivot-only P5.
0026_large.py 0.56836 -0.00005 discard P5 large calibration: logit slope delta -0.004, offset 0.001, mean residual coefficient -0.006
0027_mid.py 0.56836 -0.00005 discard P4 mid calibration: logit slope delta -0.002, offset -0.001, mean residual coefficient -0.003
0028_fine.py 0.56837 -0.00004 discard P3 fine calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.004
0029_pivot.py 0.56842 +0.00001 keep P5 pivot calibration: logit slope delta 0.0, offset 0.012, mean residual coefficient 0.0
0026–28 extensions failed including smaller P3 step requested wake 4. 0029 offset further gain. Bracket P5 penalty at fixed slope around new offset. Test smaller P3 after offset and weaker P4.
