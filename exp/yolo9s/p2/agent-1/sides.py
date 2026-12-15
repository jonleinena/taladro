import torch
torch.set_num_threads(2)
a=torch.load('boxes.pt',weights_only=True)
for l,(lo,hi) in enumerate([(0,6400),(6400,8000),(8000,8400)]):
 b=a[(a[:,0]>=lo)&(a[:,0]<hi)]
 stride=8<<l
 z=b[:,10:].reshape(-1,4,16)
 p,g=b[:,2:6],b[:,6:10]
 sign=torch.tensor([-1,-1,1,1])
 def iou(x):
  def area(v):return v.clamp(min=0).prod(1)
  inter=area(torch.minimum(g[:,2:],x[:,2:])-torch.maximum(g[:,:2],x[:,:2]))
  return inter/(area(x[:,2:]-x[:,:2])+area(g[:,2:]-g[:,:2])-inter)
 def dist(z):return (z.softmax(2)*torch.arange(16)).sum(2)
 d=dist(z)
 def score(y):
  diff=iou(p+(dist(y)-d)*stride*sign)-iou(p)
  return [round(float(diff[mask].mean()*10000),2) for mask in [b[:,1]>.08,b[:,1]>.5]]
 print(l,len(b))
 for t in [-.04,.04]:
  print(t,[score(z+t*torch.arange(16)*side[:,None]) for side in torch.eye(4)])
 for t in [-.08,.08]:
  print('bin0',t,score(z+t*(torch.arange(16)==0)))
  print('far',t,score(z+t*(torch.arange(16)>=7)))
