0001 Suppress distant P4 and P5 DFL tails to reduce excess edge distances. (-.003*(b-2).square() if bias and i else 0) 0.56767 +0.00005 keep
0002 Sharpen P5 logits slightly to reduce diffuse bin mass on large boxes. z*(.012 if i==2 else 0) 0.56766 -0.00001 discard
0003 Reduce P4 vertical overextension with a small inward tilt. (-.016*(b*torch.tensor([0,1,0,1],device=z.device)[:,None,None]) if bias and i==1 else 0) 0.56757 -0.00010 discard
0004 Compensate residual P3 right edge shortfall. (.018*b*torch.tensor([0,0,1,0],device=z.device)[:,None,None] if bias and i==0 else 0) 0.56764 -0.00003 discard
Seed 381, 1800 images, median excess LTRB in .001 cells P3 [5,5,-1,-8], P4 [13,6,0,3], P5 [14,9,2,11]. Early P4 vertical residual shrank with sample size. Both 4% temperature directions hurt mean IoU, test smaller steps.
0005 Retract P5 left edges with persistent excess. (-.021*b*torch.tensor([1,0,0,0],device=z.device)[:,None,None] if bias and i==2 else 0) 0.56773 +0.00006 keep
0006 Soften fine scale logits to correct small box undercoverage. z*(-.012 if i==0 else 0) 0.56773 +0.00000 keep
0007 Sharpen P4 peaks slightly given asymmetric calibration temperature losses. z*(.014 if i==1 else 0) 0.56765 -0.00008 discard
0008 Extend P3 bottom distances showing median shortfall. (.014*b*torch.tensor([0,0,0,1],device=z.device)[:,None,None] if bias and i==0 else 0) 0.56763 -0.00010 discard
0009 Reduce long distances above bin four on P4 and P5 given consistent split gains. (-.018*(b-4).relu() if bias and i else 0) 0.56759 -0.00014 discard
0010 Favor P3 middle distances with positive calibration gains on both halves. (.022*(b-1).relu().clamp(max=2) if bias and i==0 else 0) 0.56763 -0.00010 discard
0011 Concentrate P5 distances around bin two to reduce extreme errors. (-.012*(b-2).abs() if bias and i==2 else 0) 0.56766 -0.00007 discard
0012 Correct P4 left excess analogous to successful P5 tilt. (-.015*b*torch.tensor([1,0,0,0],device=z.device)[:,None,None] if bias and i==1 else 0) 0.56760 -0.00013 discard
0013 Transfer quadratic P4 and P5 correction to agent-3 geometry. (-.003*(b-2).square() if bias and i else 0) 0.56777 -0.00018 discard
0014 Transfer P5 left edge retraction to reduced tail modes. (-.021*b*torch.tensor([1,0,0,0],device=z.device)[:,None,None] if bias and i==2 else 0) 0.56784 -0.00011 discard
0015 Test fine scale softness after geometry transfer. z*(-.012 if i==0 else 0) 0.56794 -0.00001 discard
0016 Test isolated P5 top excess with conservative slope. (-.012*b*torch.tensor([0,1,0,0],device=z.device)[:,None,None] if bias and i==2 else 0) 0.56789 -0.00006 discard
0017 Damp high frequency variation in P5 interior bin rows without shifting endpoints. (.002*(z.roll(1,1)+z.roll(-1,1)-2*z)*((b>0)&(b<15)) if i==2 else 0) 0.56789 -0.00006 discard
0018 Increase P3 adjacent bin contrast to counteract loss of narrow modes. (-.0015*(z.roll(1,1)+z.roll(-1,1)-2*z)*((b>0)&(b<15)) if i==0 else 0) 0.56791 -0.00004 discard
0019 Suppress only rarely used P5 bins beyond twelve to limit far outliers. (-.12*(b>=12) if bias and i==2 else 0) 0.56794 -0.00001 discard
0020 Use neighboring logits for a small inward P5 distance shift. (.001*(z.roll(-1,1)-z.roll(1,1))*((b>0)&(b<15)) if i==2 else 0) 0.56781 -0.00014 discard
0013–20 no transfer to 8eb2bf3. Seed 842 1800 images P4/P5 left excess .014/.011 cells and bottom .008/.010. Agent-0 chain adds only P3 box and classification edits. Test both transfers separately per wake 3.
0021 Transfer bdd4a62 alone on agent-0 to retract P5 left edge. (-.021*b*torch.tensor([1,0,0,0],device=z.device)[:,None,None] if bias and i==2 else 0) 0.56803 -0.00010 discard
0022 Transfer 5892066 given persistent P4 and P5 excess. (-.003*(b-2).square() if bias and i else 0) 0.56798 -0.00015 discard
Wake 4: 0021 isolated bdd4a62 on 5ed2227 lost .00010, 0022 lost .00015 before new direction arrived. No further bin sweeps. On 4000 leader images P5 median L excess +.91 px interior vs -.004 any boundary. Analyze boundary signal separately.
