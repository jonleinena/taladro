0001 Suppress distant P4 and P5 DFL tails to reduce excess edge distances. (-.003*(b-2).square() if bias and i else 0) 0.56767 +0.00005 keep
0002 Sharpen P5 logits slightly to reduce diffuse bin mass on large boxes. z*(.012 if i==2 else 0) 0.56766 -0.00001 discard
0003 Reduce P4 vertical overextension with a small inward tilt. (-.016*(b*torch.tensor([0,1,0,1],device=z.device)[:,None,None]) if bias and i==1 else 0) 0.56757 -0.00010 discard
0004 Compensate residual P3 right edge shortfall. (.018*b*torch.tensor([0,0,1,0],device=z.device)[:,None,None] if bias and i==0 else 0) 0.56764 -0.00003 discard
Seed 381, 1800 images, median excess LTRB in .001 cells P3 [5,5,-1,-8], P4 [13,6,0,3], P5 [14,9,2,11]. Early P4 vertical residual shrank with sample size. Both 4% temperature directions hurt mean IoU, test smaller steps.
0005 Retract P5 left edges with persistent excess. (-.021*b*torch.tensor([1,0,0,0],device=z.device)[:,None,None] if bias and i==2 else 0) 0.56773 +0.00006 keep
