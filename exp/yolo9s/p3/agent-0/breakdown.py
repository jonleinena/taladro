"""Calib-only COCO-style AP at .01 score floor with independent matching per IoU threshold."""
from pathlib import Path
import numpy as np
files=sorted(Path('.').glob('replay*.npz'),key=lambda p:int(p.stem[6:]))
data=np.concatenate([np.load(p)['rows'] for p in files])
counts=np.load(files[-1])['counts']
print(files[-1],len(data))
def ap(rows):
 j,v,c,z,y,l,k=rows.T
 aps=[]
 for i,n in enumerate(counts):
  if n==0: continue
  idx=np.flatnonzero(c==i)
  idx=idx[np.argsort(-z[idx],kind='stable')]
  valid=(y[idx,None].astype(int)&(2**np.arange(10)))>0
  tp=valid.cumsum(0)
  prec=tp/np.arange(1,len(idx)+1)[:,None]
  prec=np.vstack([np.maximum.accumulate(prec[::-1],axis=0)[::-1],np.zeros(10)])
  recall=n*np.arange(101)/100
  aps.append([prec[np.searchsorted(tp[:,h],recall),h].mean() for h in range(10)])
 return np.array(aps)
current=data[data[:,1]==0]
base=ap(current)
print('current',base.mean())
keys=lambda x: x[:,0]*8400+x[:,6]
for i in range(1,5):
 rows=data[data[:,1]==i]
 d=1e6*(base-ap(rows))
 effect=d.mean(1)
 changed=np.setxor1d(keys(current),keys(rows))
 print(['','all','P3','P4','P5'][i],round(d.mean()),'low/high',round(d[:,:5].mean()),round(d[:,5:].mean()),'classes up/down',sum(effect>0),sum(effect<0),'changed',len(changed))
