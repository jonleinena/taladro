import torch
torch.set_num_threads(2)
a=torch.load(__import__("sys").argv[1],weights_only=True)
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
 w=b[:,1]
 base=iou(p)
 print(l,len(b),'median excess, thousandths',(((p-g)*sign/stride).median(0).values*1000).round().tolist())
 def assess(slope):
  pred=p+(dist(z+torch.tensor(slope)[:,None]*torch.arange(16))-d)*stride*sign
  q=iou(pred)
  change=(q-base)*10000
  weighted=change*w/w.mean()
  th=torch.arange(10)*.05+.50
  net=((q[:,None]>=th).int()-(base[:,None]>=th).int()).sum()
  return [round(float(v),2) for v in (change.mean(),weighted.mean(),weighted.std()/len(b)**.5,net)]
 for side in torch.eye(4):
  print(assess((-.025*side).tolist()))
 print('joint',assess([[0,-.015,0,0],[-.02,-.02,0,-.025],[-.035,-.015,0,-.015]][l]))
