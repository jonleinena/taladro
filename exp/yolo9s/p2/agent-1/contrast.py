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
 # Boundary separability with fixed, linear logit contrasts.
 y=z[:,3]
 boundary=margins[:,3]<2
 for name,value in [('near',y[:,0]-y[:,2]),('tail',y[:,15]-y[:,6]),('mid',y[:,3]-y[:,8]),('curve',y[:,0]+y[:,6]-2*y[:,3]),('farcurv',y[:,3]+y[:,15]-2*y[:,9])]:
  lo,hi=value[boundary],value[~boundary]
  auc=(lo[:,None]>hi).float().mean()
  print(name,stats([auc,lo.mean(),hi.mean(),hi.std()]))
