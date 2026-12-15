"""Within-class, within-level and within-score-bin quality association."""
import numpy as np
j,c,l,z,q,s=np.load('signal.npy').T
def report(mask):
 def residual(x):
  k=((c*3+l)*100+np.floor((z+4)*4)).astype(int)
  return x-np.bincount(k,x)[k]/np.bincount(k)[k]
 # Remove within-bin variation in logits as well.
 def adjust(x):
  a=residual(z)[mask]; b=residual(x)[mask]
  return b-a*((a@b)/(a@a))
 x=adjust(s)
 y=adjust(q)
 coef=(x@y)/(x@x)
 cluster=np.bincount(j[mask].astype(int),x*(y-coef*x))
 se=np.linalg.norm(cluster)/(x@x)
 print(len(x),round(float(s[mask].mean()),3),round(float(x.std()),3),round(float(coef),5),round(float(se),5))
print(len(j),int(j.max()+1))
for i in range(3):
 for t in [z<0,z>=0,l>=0]:
  report((l==i)&t)
report(l>=0)
