"""Approximate class-balanced AP with fixed matches and observed positives as denominator."""
import numpy as np
c,l,v,u=np.load('quality.npy').T
l=l.astype(int)
z=np.log(v/(1-v))
def compare(mask):
 sets=[]
 for j in range(80):
  t=mask&(c==j)
  if u[t].sum()<15:continue
  sets.append((z[t],l[t],(u[t,None]>(np.arange(10)+.5)/10)))
 def ap(a,b):
  res=[]
  for x,i,y in sets:
   order=np.argsort(-(x*(1+np.array(a)[i])+np.array(b)[i]))
   g=y[order]
   p=g.cumsum(0)/np.arange(1,len(g)+1)[:,None]
   res.append((np.maximum.accumulate(p[::-1],axis=0)[::-1]*g).sum(0)/max(1,g[:,0].sum()))
  return np.array(res)
 a=np.array([-.09,0,.09])
 baseline=ap(a,-.2*a)
 for k in [0,.03,.06,.09,.12]:
  for pivot in ([.2] if k==0 else [-.5,.2,.8]):
   d=ap(a*k/.09,-pivot*a*k/.09)-baseline
   print(k,pivot,round(d.mean()*1e6),round(d[:,6:].mean()*1e6))
 for i in range(3):
  for shift in [-.06,.06]:
   for slope in [0,1]:
    d=ap(a+slope*np.eye(3)[i]*shift,-.2*a+(1-slope)*np.eye(3)[i]*shift)-baseline
    print(i,shift,slope,round(d.mean()*1e6),round(d[:,6:].mean()*1e6))
if __name__=='__main__': compare(v>0)
