from compare import *
delta={}
for a in range(80):
 e,n=estimate(a,j>=0)
 if n>=20 and all(e*estimate(a,j%2==k)[0]>0 for k in range(2)):
  delta[a]=round(max(-.01,min(.01,e*.2)),5)
assert delta
with open('edits/0001_precision.py','w') as f:
 print('"""Adjust P5 class biases by split-consistent matched-score precision gaps against P4, capped at 0.01."""',file=f)
 print('def edit(model,ctx):',file=f)
 print('    for index, delta in',delta,'.items():',file=f)
 print('        model.head.class_convs[2][2].bias[index] += delta',file=f)
