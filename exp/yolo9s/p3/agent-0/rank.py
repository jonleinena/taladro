import numpy as np
j,c,l,z,q,m=np.load('signal.npy').T
l=l.astype(int)
m+=17+l
print(len(z),max(j))
for i in range(3):
 t=l==i
 print(i,np.percentile(m[t],[10,50,90]),np.polyfit(z[t],m[t],1))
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
if __name__=='__main__':
 base=ap(z)
 for key,x in [('offset',np.ones(len(l))),('slope',z-.8),('mean',-m)]:
  for i in range(3):
   for a in ([-.04,.04] if key!='mean' else [-.01,.01,.025]):
    d=(ap(z+a*x*(l==i))-base)*1e6
    print(key,i,a,round(d.mean()),round(d[:,6:].mean()),round(d.mean(1).std()/np.sqrt(len(d))))
