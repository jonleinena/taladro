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
 bins=torch.arange(16)
 if l:z-=.003*(bins-2).square()
 d=dist(z)
 w=b[:,1]
 base=iou(p)
 scores=[]
 for name,delta in [('lap',(z.roll(1,2)+z.roll(-1,2)-2*z)*.003*((bins>0)&(bins<15))),('shift',(z.roll(1,2)-z.roll(-1,2))*.002*((bins>0)&(bins<15))),('tail',.018*(bins-4).relu()),('near',.025*(bins==0)),('size',.02*(bins-2).abs()),('bend',.025*(bins-1).relu().clamp(max=2)),('local',.008*(z-z.mean(2,keepdim=True))*(bins<2)),('end',.15*(bins>=12)),('curvature',.002*(bins-4).square()),*[(str(k),.03*(bins==k)) for k in range(9)]]:
  for direction in [-1,1]:
   q=iou(p+(dist(z+direction*delta)-d)*stride*sign)
   v=(q-base)*w/w.mean()*100000
   scores.append((round(float(v.mean()),2),name,direction,round(float(v[:len(v)//2].mean()),2),round(float(v[len(v)//2:].mean()),2)))
 print(l,sorted(scores,reverse=True)[:6])
