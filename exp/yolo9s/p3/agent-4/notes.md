64 images seed 42 first/second RMS standardized mean drift P3 .059/.039 P4 .088/.078 P5 .135/.116. Median SD ratios 1.023/1.004, 1/.961, .993/.965. P5 first 5% pooled 256 scored .56760 discard. Test second stage separately and P3 first for opposite spread.
0002_pfiveb.py 0.56763 keep Blend [2][1] anchor BN 5 percent toward pooled calibration moments for drift correction.
0003_pfourb.py 0.56762 discard Blend [1][1] anchor BN 5 percent toward pooled calibration moments for drift correction.
0004_pthreeb.py 0.56763 discard Blend [0][1] anchor BN 5 percent toward pooled calibration moments for drift correction.
0005_pthreea.py 0.56760 discard Blend [0][0] anchor BN 5 percent toward pooled calibration moments for drift correction.
Only P5 second helped. Check dose and isolate moments there.
0006_pfoura.py 0.56762 discard Blend [1][0] anchor BN 5 percent toward pooled calibration moments for drift correction.
0007_more.py 0.56759 discard Blend [2][1] anchor BN 5 percent toward pooled calibration moments for drift correction.
0008_mean.py 0.56760 discard Blend [2][1] anchor BN 8 percent toward pooled calibration moments for drift correction.
0009_var.py 0.56765 keep Blend [2][1] anchor BN 8 percent toward pooled calibration moments for drift correction.
0008 mean only hurt, 0009 variance only helped. Test variance transfer, especially P4 second with similar spread deficit.
0010_fourvar.py 0.56763 discard Blend [1][1] anchor BN 8 percent toward pooled calibration moments for drift correction.
0011_threevar.py 0.56764 discard Blend [0][1] anchor BN 8 percent toward pooled calibration moments for drift correction.
0012_fivevar.py 0.56755 discard Blend [2][1] anchor BN 10 percent toward pooled calibration moments for drift correction.
0013_firstvar.py 0.56762 discard Blend [2][0] anchor BN 8 percent toward pooled calibration moments for drift correction.
Variance transfer failed, 10% more overshot. Retest P5 on agent-3 after grouped SVD edits.
0014_transfer.py 0.56794 discard Blend [2][1] anchor BN 5 percent toward pooled calibration moments for drift correction.
0015_transvar.py 0.56794 discard Blend [2][1] anchor BN 8 percent toward pooled calibration moments for drift correction.
0016_fourvar.py 0.56797 discard Blend [1][1] anchor BN 4 percent toward pooled calibration moments for drift correction.
0017_threevar.py 0.56798 keep Blend [0][1] anchor BN 4 percent toward pooled calibration moments for drift correction.
P5 failed transfer. P3 second variance 4% kept after P3 SVD. Probe small upstream shifts.
0018_firstvar.py 0.56797 discard Blend [0][0] anchor BN 3 percent toward pooled calibration moments for drift correction.
0019_firstmean.py 0.56799 keep Blend [0][0] anchor BN 3 percent toward pooled calibration moments for drift correction.
0020_secondmean.py 0.56798 discard Blend [0][1] anchor BN 3 percent toward pooled calibration moments for drift correction.
0021_morevar.py 0.56798 discard Blend [0][1] anchor BN 4 percent toward pooled calibration moments for drift correction.
First mean 3% kept. Second mean and extra variance failed. Test transfer onto agent-0 class calibration.
0022_threevar.py 0.56837 keep Blend [0][1] anchor BN 4 percent toward pooled calibration moments for drift correction.
0023_threemean.py 0.56837 keep Blend [0][0] anchor BN 3 percent toward pooled calibration moments for drift correction.
0024_fourmean.py 0.56836 discard Blend [1][0] anchor BN 3 percent toward pooled calibration moments for drift correction.
0025_fivemean.py 0.56834 discard Blend [2][0] anchor BN 3 percent toward pooled calibration moments for drift correction.
Both P3 edits kept f467de4. Other first means failed. Core probes use central half to reduce padding bias.
0026_corevar.py 0.56836 discard Blend [0][1] anchor BN 3 percent toward pooled calibration moments for drift correction.
0027_coremean.py 0.56839 keep Blend [0][0] anchor BN 2 percent toward pooled calibration moments for drift correction.
0028_corevar.py 0.56837 discard Blend [1][1] anchor BN 3 percent toward pooled calibration moments for drift correction.
0029_corevar.py 0.56836 discard Blend [2][1] anchor BN 3 percent toward pooled calibration moments for drift correction.
Central P3 first mean +.00002, central variance consistently harmful. Test mean across scales and repeat.
0030_coremean.py 0.56837 discard Blend [1][0] anchor BN 2 percent toward pooled calibration moments for drift correction.
0031_coremean.py 0.56833 discard Blend [2][0] anchor BN 2 percent toward pooled calibration moments for drift correction.
0032_coremean.py 0.56839 discard Blend [0][1] anchor BN 2 percent toward pooled calibration moments for drift correction.
0033_coremean.py 0.56838 discard Blend [0][0] anchor BN 2 percent toward pooled calibration moments for drift correction.
Central mean failed other stages and repeat. Wake 5 transfer P3 central mean then isolate P3 variance on centered SVD.
0034_coremean.py 0.56849 discard Blend [0][0] anchor BN 2 percent toward pooled calibration moments for drift correction.
0035_threevar.py 0.56846 discard Blend [0][1] anchor BN 4 percent toward pooled calibration moments for drift correction.
0036_threemean.py 0.56851 discard Blend [0][0] anchor BN 3 percent toward pooled calibration moments for drift correction.
0037_corevar.py 0.56847 discard Blend [0][0] anchor BN 2 percent toward pooled calibration moments for drift correction.
Transfer failed on 32e93a8. Test smaller P3 steps given sensitivity to SVD.
0038_coremean.py 0.56851 discard Blend [0][0] anchor BN 0.75 percent toward pooled calibration moments for drift correction.
0039_smallvar.py 0.56851 keep Blend [0][1] anchor BN 1 percent toward pooled calibration moments for drift correction.
0040_smallmean.py 0.56852 keep Blend [0][1] anchor BN 1 percent toward pooled calibration moments for drift correction.
0041_firstvar.py 0.56849 discard Blend [0][0] anchor BN 1 percent toward pooled calibration moments for drift correction.
1% P3 second var and mean both kept. Wake 6 combines them on 321988b.
0042_combined.py 0.56855 keep Blend [0][1] anchor BN 1 percent toward pooled calibration moments for drift correction.
0043_halfmean.py 0.56854 discard Blend [0][1] anchor BN 0.5 percent toward pooled calibration moments for drift correction.
Combined 1% succeeded .5685492356. Extra mean hurt. 0044 blocked by budget before smoke.
