import numpy as np
c,l,v,u=np.load('quality.npy').T
z=np.log(v/(1-v))
edges=np.arange(-3,3.51,.5)
X=[];Y=[];W=[]
for lo in edges:
 k=(z>=lo)&(z<lo+.5)
 if k.sum()<15:continue
 avg=u[k].mean()
 slope=max(.08,avg*(1-avg))
 row=[]
 for i in range(3):
  t=k&(l==i)
  n=t.sum()
  if n<4:continue
  residual=(u[t].mean()-avg)/slope-(z[t].mean()-z[k].mean())
  row.append((n,round(residual,2)))
  X.append([float(i==j)*a for j in range(3) for a in [1,lo+.25]])
  Y.append(residual);W.append(n*slope**2)
 print(lo,row)
X=np.array(X);W=np.array(W)
print(len(c),np.linalg.solve(X.T@(W[:,None]*X)+2*np.eye(6),X.T@(W*Y)))
