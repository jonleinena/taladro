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
 stats=[]
 for j in range(15):
  gap=z[:,:,j+1]-z[:,:,j]
  for name,x in [('constant',torch.ones_like(gap)*.02),('gap',gap*.012),('peak',(z[:,:,j]+z[:,:,j+1]-2*z.mean(2))*.0015),('skew',(z[:,:,min(j+2,15)]-z[:,:,max(j-1,0)])*.004)]:
   for direction in [-1,1]:
    y=z.clone()
    y[:,:,j]-=direction*x*.5
    y[:,:,j+1]+=direction*x*.5
    q=iou(p+(dist(y)-d)*stride*sign)
    v=(q-base)*w/w.mean()*1e6
    parts=[float(v[h].mean()) for h in [border,~border,b[:,-1]%2==0,b[:,-1]%2==1]]
    net=sum(int((q>=t).sum()-(base>=t).sum()) for t in [.5+.05*k for k in range(10)])
    se=float(v.std()/len(v)**.5)
    stats.append((round(float(v.mean())-se,2),j,name,direction,round(float(v.mean()),2),round(se,2),[round(r,2) for r in parts],net))
 for row in sorted(stats,reverse=True)[:8]:print(row)
