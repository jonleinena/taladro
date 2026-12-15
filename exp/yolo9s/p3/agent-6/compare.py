import numpy as np
j,c,l,z,q,m=np.load('signal.npy').T
def estimate(a,mask):
 t=(c==a)&(l>0)&mask&(z>-3)
 b=np.floor(z[t]*4).astype(int)+12
 x=(l[t]==2).astype(float)
 y=q[t]
 def center(v):
  return v-(np.bincount(b,v)/np.maximum(1,np.bincount(b)))[b]
 x=center(x)
 y=center(y)
 return round(x@y/max(1,x@x),5),round(float(x@x),1)
print(j.max())
for a in range(80):
 e,n=estimate(a,j>=0)
 if n>=20:
  print(a,e,n,estimate(a,j%2==0)[0],estimate(a,j%2==1)[0])
