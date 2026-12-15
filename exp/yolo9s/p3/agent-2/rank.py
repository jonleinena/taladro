import numpy as np,glob
paths=[l.split()[1:] for l in open('single.log') if l.startswith('slice')]
def rank():
 data=np.stack([np.load(f) for f in glob.glob('single*.npy')])
 for i,(name,a,b) in enumerate(paths):
  if '.0.' not in name: continue
  x=data[:,i]
  d=x[:,1]*.4-x[:,0]+2*x[:,2]
  print(i,name[10:24],a,b,x.sum(0).round(3),np.sign(d).sum(),len(d))
if __name__=='__main__': rank()
