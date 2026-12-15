"""Held-out conditional associations after excluding the hypothesis sample."""
import numpy as np
data=np.load('signal.npy')
j,c,l,z,q,s=data[data[:,0]>=150].T
def measure(t):
 x=s[t]
 y=q[t]
 a=z[t]
 group=((3*c[t]+l[t])*100+np.floor((a+4)*4)).astype(int)
 def center(v):
  return v-np.bincount(group,v)[group]/np.bincount(group)[group]
 x,y,a=map(center,[x,y,a])
 x-=a*(x@a)/(a@a)
 y-=a*(y@a)/(a@a)
 coef=(x@y)/(x@x)
 se=np.linalg.norm(np.bincount(j[t].astype(int),x*(y-coef*x)))/(x@x)
 num=np.bincount(c[t].astype(int),x*y,minlength=80)
 den=np.bincount(c[t].astype(int),x*x,minlength=80)
 valid=den>100
 print(len(x),round(float(coef),5),round(float(se),5),int((num[valid]<0).sum()),int(valid.sum()))
for t in [j>=0,j%2==0,j%2==1,c!=0,z<0,z>=0,l==0,l==1,l==2]:
 measure(t)
