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
