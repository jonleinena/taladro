import numpy as np
j,c,l,z,q,m=np.load('signal.npy').T
m+=17+l
z=np.select([l==0,l==2],[z-.008*m,1.02*(z+.01/.98*m+.02)-.016],z)
def regress(t):
 x=np.stack([m[t],z[t],q[t]])
 _,i=np.unique(c[t]*100+np.floor(z[t]*4),return_inverse=True)
 x-=np.stack([np.bincount(i,a)/np.bincount(i) for a in x])[:,i]
 r,s,y=x
 r-=s*(r@s)/(s@s)
 beta=r@y/(r@r)
 se=np.linalg.norm(np.bincount(j[t].astype(int),r*(y-beta*r)))/(r@r)
 return np.round([beta,se],5)
for a in range(3):
 print(a,[regress((l==a)&mask) for mask in [z<10,z<-1,(z>=-1)&(z<1),z>=1,c!=0]])
