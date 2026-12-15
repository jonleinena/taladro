import torch
torch.set_num_threads(2)
a=torch.load('border.pt',weights_only=True)
for l,(lo,hi) in enumerate([(0,6400),(6400,8000),(8000,8400)]):
 b=a[(a[:,0]>=lo)&(a[:,0]<hi)]
 stride=8<<l
 z=b[:,10:74].reshape(-1,4,16)
 p,g=b[:,2:6],b[:,6:10]
 sign=torch.tensor([-1,-1,1,1])
 def iou(x):
  def area(v):return v.clamp(min=0).prod(1)
  inter=area(torch.minimum(g[:,2:],x[:,2:])-torch.maximum(g[:,:2],x[:,:2]))
  return inter/(area(x[:,2:]-x[:,:2])+area(g[:,2:]-g[:,:2])-inter)
 def dist(z):return (z.softmax(2)*torch.arange(16)).sum(2)
 d=dist(z)
 extent=b[:,74:].repeat(1,2)
 margins=torch.cat((g[:,:2],extent[:,2:]-g[:,2:]),1)
 def clip(x):return torch.minimum(x.clamp(min=0),extent)
 def stats(x):return [round(float(t),2) for t in x]
 print('P',3+l,len(b))
 for side in range(4):
  edge=margins[:,side]<2
  excess=(p-g)[:,side]*sign[side]
  print(side,int(edge.sum()),stats([excess[edge].median(),excess[~edge].median()]))
 for label,slopes in [('trim',[[0]*4,[-.02,-.02,0,-.025],[-.035,-.015,0,-.015]][l]),('undo',[[.025,-.035,-.04,.03],[.025,0,-.04,0],[0,0,-.04,0]][l])]:
  pred=p+(dist(z+torch.tensor(slopes)[:,None]*torch.arange(16))-d)*stride*sign
  edge=margins.min(1).values<2
  for f in [lambda x:x,clip]:
   gain=1e4*(iou(f(pred))-iou(f(p)))
   print(label,f.__name__,int(edge.sum()),stats([gain.mean(),gain[edge].mean(),gain[~edge].mean()]))
