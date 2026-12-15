import numpy as np
j,c,l,z,q,m,*u=np.load('current.npy').T
def scan(t):
 _,i=np.unique(c[t]*100+np.floor(z[t]*4),return_inverse=True)
 X=np.stack([z,m,*u,q])[:,t]
 X-=np.stack([np.bincount(i,a)/np.bincount(i) for a in X])[:,i]
 x=X[:-1].T
 y=X[-1]
 A=np.linalg.pinv(x.T@x)@x.T
 b=A@y
 err=y-x@b
 se=np.array([np.linalg.norm(np.bincount(j[t].astype(int),a*err)) for a in A])
 print(len(y),np.round(b,5),np.round(b/se,2))
for a in range(3):
 t=l==a
 print(a,np.round([np.polyfit(z[t],x[t],1) for x in [m,*u]],3))
 scan(t)
 scan(t&(c!=0))
