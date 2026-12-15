"""Estimate relative cross-scale corrections within class and narrow confidence bands."""
import numpy as np
c,l,v,u=np.load('quality.npy').T
z=np.log(v/(1-v))
est=np.zeros((80,3,2))
counts=[]
for j in range(80):
 A=np.zeros((6,6))
 h=np.zeros(6)
 for lo in np.arange(-3,3,.5):
  k=(z>=lo)&(z<lo+.5)
  t=k&(c==j)
  if t.sum()<6:continue
  p=u[k].mean()
  slope=max(.08,p*(1-p))
  Z=z[t]
  X=np.eye(3)[l[t].astype(int)]
  X=np.concatenate([X,X*(lo+.25)],axis=1)*slope
  X-=X.mean(0)
  A+=X.T@X
  h+=X.T@(u[t]-slope*Z)
 counts.append(np.trace(A[:3,:3]))
 if counts[-1]>1:
  est[j]=np.linalg.solve(A+np.diag([12]*3+[28]*3),h).reshape(2,3).T
print(len(c),sum(np.array(counts)>1))
for j in np.argsort(counts)[-6:]:
 print(j,round(float(counts[j]),2),est[j].round(3).tolist())
if __name__=='__main__' and __import__('sys').argv[1:]:
 from loop import trial
 a=est.round(4)
 trial('classfit','Shrink within-class IoU coverage corrections for scales competing at similar scores',f"""coeff = w.new_tensor({a.tolist()})[:,i]
s = 1+coeff[:,1]
w.mul_(s[:,None])
b.mul_(s).add_(coeff[:,0])""")
