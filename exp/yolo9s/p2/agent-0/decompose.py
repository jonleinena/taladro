"""Partition the fixed-match ranking change into scale-wise affine and residual terms."""
import numpy as np
image,c,l,z,q,s=np.load('signal.npy').T
d=-.02*(s+17+l)
trend=np.empty_like(d)
for i in range(3):
 k=l==i
 a,b=np.polyfit(z[k],d[k],1)
 trend[k]=z[k]*a+b
 print(i,'slope/intercept',round(float(a),5),round(float(b),5),'residual SD',round(float((d-trend)[k].std()),4))
def proxy(t):
 out=[]
 for j in range(80):
  k=t&(c==j)
  if q[k].sum()<10:continue
  def ap(x):
   y=q[k][np.argsort(-x[k])]
   return np.mean(y*np.cumsum(y)/np.arange(1,len(y)+1))*len(y)/np.sum(y)
  out.append([ap(z+x)-ap(z) for x in [d,trend,d-trend]])
 out=np.array(out)
 print(len(out),'all/trend/residual x1e6',np.round(out.mean(0)*1e6),'positive classes',(out>0).sum(0))
proxy(image>=0)
proxy((image>=150)&(image%2==0))
proxy((image>=150)&(image%2==1))
