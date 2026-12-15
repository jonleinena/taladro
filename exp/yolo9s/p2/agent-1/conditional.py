import torch
torch.set_num_threads(2)
p=torch.load('/work/weights/LibreYOLO9s.pt',weights_only=False,map_location='cpu')['model']
a=torch.load(__import__('sys').argv[1],weights_only=True)
for l,(lo,hi) in enumerate([(0,6400),(6400,8000),(8000,8400)]):
 b=a[(a[:,0]>=lo)&(a[:,0]<hi)]
 z=b[:,10:74].reshape(-1,4,16)
 g=b[:,6:10]
 margins=torch.cat((g[:,:2],b[:,74:]-g[:,2:]),1)
 w=p[f'head.cv2.{l}.2.weight'].float().reshape(4,16,-1)
 bias=p[f'head.cv2.{l}.2.bias'].float().reshape(4,16)
 slope=torch.tensor([[-.025,.035,.04,-.03],[-.025,0,.04,0],[0,0,.04,0]])[l]
 bias=bias+slope[:,None]*(torch.arange(16)-4)
 print('P',l+3,w.shape)
 if l!=1:continue
 slopes=torch.zeros(len(b),4)
 for j in range(4):
  h=(z[:,j]-bias[j])@torch.linalg.pinv(w[j]).T
  if j==3:break
  value=h[:,[4,12,10][j]]
  e=(b[:,2+j]-g[:,j])*[-1,-1,1,1][j]
  slopes[:,j]=-.01*(value-[.368,1.521,1.529][j])/[1.417,1.658,1.898][j]
  flag=margins[:,j]<2
  print('edge auc',j,(value[flag,None]>value[~flag]).float().mean().item())
 extent=b[:,74:].repeat(1,2)
 def iou(x):
  x=torch.minimum(x.clamp(min=0),extent)
  def area(v):return v.clamp(min=0).prod(1)
  inter=area(torch.minimum(g[:,2:],x[:,2:])-torch.maximum(g[:,:2],x[:,:2]))
  return inter/(area(x[:,2:]-x[:,:2])+area(g[:,2:]-g[:,:2])-inter)
 bins=torch.arange(16)
 def dist(z):return (z.softmax(2)*bins).sum(2)
 x=b[:,2:6]
 q=iou(x)
 edge=margins.min(1).values<2
 print(len(q))
 for direction in [*torch.eye(4)[:3],torch.ones(4),-torch.ones(4)]:
  pred=x+(dist(z+(slopes*direction)[:,:,None]*bins)-dist(z))*16*torch.tensor([-1,-1,1,1])
  gain=(iou(pred)-q)*1e4
  print(direction.tolist(),[round(float(a),3) for a in [gain.mean(),gain[edge].mean(),gain[~edge].mean(),gain.std()/len(q)**.5]])
