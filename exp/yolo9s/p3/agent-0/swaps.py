import numpy as np
j,l,k,a,s,z,q,h,c=np.load('swaps.npy').T
quality=np.clip(np.floor((q-.5)*20+1),0,10)/10
for i in range(3):
 for kind in [0,1]:
  for step in [-.02,.02]:
   t=(l==i)&(k==kind)&(a==step)
   gains=s[t]*quality[t]/(1+np.exp(-z[t]))
   print(i,kind,step,t.sum(),int(s[t].sum()),round(gains.sum(),3),round(np.linalg.norm(np.bincount(j[t].astype(int),gains)),3))
