import torch,sys
torch.set_num_threads(2)
a=torch.load(sys.argv[1],weights_only=True)
print(len(a))
for l,(lo,hi) in enumerate([(0,6400),(6400,8000),(8000,8400)]):
 b=a[(a[:,0]>=lo)&(a[:,0]<hi)]
 stride=8<<l
 z=b[:,10:74].reshape(-1,4,16)
 p,g=b[:,2:6],b[:,6:10]
 sign=torch.tensor([-1,-1,1,1])
 extent=b[:,74:76].repeat(1,2)
 border=((g[:,:2]<2)|(g[:,2:]>extent[:,2:]-2)).any(1)
 def iou(x):
  x=torch.minimum(x.clamp(min=0),extent)
  def area(v):return v.clamp(min=0).prod(1)
  inter=area(torch.minimum(g[:,2:],x[:,2:])-torch.maximum(g[:,:2],x[:,:2]))
  return inter/(area(x[:,2:]-x[:,:2])+area(g[:,2:]-g[:,:2])-inter)
 bins=torch.arange(16)
 def dist(z):return (z.softmax(2)*bins).sum(2)
 d=dist(z)
 w=b[:,1]
 base=iou(p)
 print('P',l+3,len(b),border.float().mean().item())
 for mask in [border,~border]:
  print('median px',((p-g)*sign)[mask].median(0).values.tolist())
 for side in range(4):
  edge=(g[:,side]<2) if side<2 else (g[:,side]>extent[:,side]-2)
  train=b[:,-1]<=2000
  valid=~train
  if not valid.any():continue
  h=z[:,side].double()
  # Subtract the part predicted by distance bin before comparing edge means
  group=d[:,side].round().long()
  centered=h.clone()
  for j in range(16):
   m=group==j
   if (m&train).any():centered[m]-=h[m&train].mean(0)
  x=centered[train]
  shift=x[edge[train]].mean(0)-x[~edge[train]].mean(0)
  vec=torch.linalg.solve(x.T@x/len(x)+.05*torch.eye(16),shift)
  if l==2 and side==0:
   ref=h@vec
   mu=ref[train&~edge].mean()
   sd=ref[train&~edge].std()
   torch.save((vec/sd,mu/sd),"signal.pt")
  raw=h@vec
  raw=((raw-raw[train&~edge].mean())/raw[train&~edge].std()).float()
  u=raw[valid]
  e=edge[valid]
  rank=u.argsort().argsort().float()
  auc=(rank[e].mean()-(e.sum()-1)/2)/(~e).sum()
  v=((p-g)*sign)[:,side]
  print('LTRB'[side],int(e.sum()),round(float(auc),3),*[round(float(v[mask].median()),3) for mask in [valid&edge,valid&~edge,valid&(raw>1.5),valid&(raw<0)]])
