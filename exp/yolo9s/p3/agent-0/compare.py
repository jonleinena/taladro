import numpy as np
j,c,l,z,q,m,*u=np.load('current.npy').T
l=l.astype(int)
m+=17+l
sets=[]
for k in range(80):
 t=c==k
 if q[t].sum()<12: continue
 sets.append((np.where(t)[0],q[t,None]>(np.arange(10)+.5)/10))
def ap(score):
 result=[]
 for idx,y in sets:
  g=y[np.argsort(-score[idx])]
  p=g.cumsum(0)/np.arange(1,len(g)+1)[:,None]
  result.append((np.maximum.accumulate(p[::-1],axis=0)[::-1]*g).sum(0)/max(1,g[:,0].sum()))
 return np.array(result)
z=z+(l==2)*(.012-.004*(m+.012))
base=ap(z)
for i in range(3):
 for x in [np.ones(len(z))*.012,-.004*m,-.01*(z-.8),-.001*(u[1]-[8.7,1.3,4.6][i])]:
  for a in [-1,1]:
   d=(ap(z+a*x*(l==i))-base)*1e6
   print(i,a,round(d.mean()),round(d[:,6:].mean()),round(d.mean(1).std()/np.sqrt(len(d))))
