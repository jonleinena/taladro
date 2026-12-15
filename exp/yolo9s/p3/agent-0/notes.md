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
0030_fixed.py 0.56843 +0.00001 keep P5 fixed calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.004
0031_relax.py 0.56839 -0.00004 discard P5 relax calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient 0.005
0032_tiny.py 0.56841 -0.00002 discard P3 tiny calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.002
0033_retreat.py 0.56834 -0.00009 discard P4 retreat calibration: logit slope delta 0.002, offset 0.001, mean residual coefficient 0.003
0030 fixed P5 helped, reversal and smaller P3 step failed, P4 retreat failed. On 12b40f3 calib 2450 images mode 2 controlling score class mean and modes 1/3/4: P3 -.00072 t -3.49 P4 -.00114 t -3.00. Excluding person -.0006/-.00141. Shrink implied logit corrections ~80%. Use CPU SVD as in modes.py.
0034_component.py 0.56838 -0.00005 discard P3 common score correction from class mode 2, coefficient -.0015 centered at 8.7
0035_component.py 0.56809 -0.00034 discard P4 common score correction from class mode 2, coefficient -.002 centered at 1.3
0036_component.py 0.56835 -0.00008 discard P4 common score correction from class mode 4, coefficient .001 centered at 8.5
0037_component.py 0.56839 -0.00004 discard P5 common score correction from class mode 2, coefficient -.001 centered at 4.6
0034–37 all failed, P4 mode2 -.00034 especially. Conditional pooled quality need not predict class AP. 3750-image fixed AP compare.py supports P5 -.004 mean (+35 micro), P5 and P3 softened 1% around .8 (+14/+17), P4 1% sharper (+30). Test smaller slope changes.
0038_isolate.py 0.56838 -0.00005 discard P5 isolate calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.004
0039_flatten.py 0.56842 -0.00001 discard P5 flatten calibration: logit slope delta -0.006, offset 0.005, mean residual coefficient 0.0
0040_small.py 0.56839 -0.00004 discard P3 small calibration: logit slope delta -0.006, offset 0.005, mean residual coefficient 0.0
0041_slope.py 0.56836 -0.00007 discard P4 slope calibration: logit slope delta 0.006, offset -0.005, mean residual coefficient 0.0
0038–41 no further gain on slopes or P5 mean. Wake 5 reviewed agent-3 36–39 centered box SVD edits on 7fbe9f7. Adopt for P5 +.006 test.
0042_offset.py 0.56851 +0.00000 keep P5 offset calibration: logit slope delta 0.0, offset 0.006, mean residual coefficient 0.0
0042 exact +.000001566. 5300-image fixed AP weakly favors +.006 P4 especially high IoU, -.006 P3 high IoU and P5 further offset. Probe offsets only.
0043_midpoint.py 0.56850 -0.00001 discard P4 midpoint calibration: logit slope delta 0.0, offset 0.006, mean residual coefficient 0.0
0044_smallbias.py 0.56849 -0.00002 discard P3 smallbias calibration: logit slope delta 0.0, offset -0.006, mean residual coefficient 0.0
0045_advance.py 0.56851 -0.00000 discard P5 advance calibration: logit slope delta 0.0, offset 0.004, mean residual coefficient 0.0
0043–45 near offsets failed. Crossover on 600 images: ±.02 P5 bias only 4/6 changed entries vs 168/149 with residual correction. Positive penalty weighted quality mass +.217 vs reversal -.239; noisy. Probe P5 half increment and opposite P4 offset.
0046_gentle.py 0.56849 -0.00002 discard P5 gentle calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.002
0047_middlebias.py 0.56852 +0.00001 keep P4 middlebias calibration: logit slope delta 0.0, offset -0.006, mean residual coefficient 0.0
0046 P5 penalty failed. 0047 P4 -.006 gained .000003019 exact. At 1400 swaps probe favors P3 up/P4 down, strongly correlated switches. Try further half P4 and isolated P3 positive bias.
0048_reduce.py 0.56851 -0.00001 discard P4 reduce calibration: logit slope delta 0.0, offset -0.003, mean residual coefficient 0.0
0049_finebias.py 0.56848 -0.00004 discard P3 finebias calibration: logit slope delta 0.0, offset 0.005, mean residual coefficient 0.0
0048/49 failed. Wake 6 read 321988b notes and edits, adopted 0.56854. Last successful P3 step 0022 -.008. Retest half.
0050_half.py 0.56852 -0.00002 discard P3 half calibration: logit slope delta 0.0, offset 0.0, mean residual coefficient -0.004
0050 half step lost .00002. Retain 321988b. CPU replay.py on this parent reverses 0014/15/16/18/20/21/22/24/29/30 (only these survive in final parent), preserving box edits and class-pair transformations. Rerun NMS and per-threshold matching. Approximation: floor .01, prefilter original current probability >.009, no crowd handling or maxDets per category, 101 point interpolation on calib.
