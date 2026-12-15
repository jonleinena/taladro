import torch
torch.set_num_threads(2)
p=torch.load('/work/weights/LibreYOLO9s.pt',weights_only=False,map_location='cpu')['model']
a=torch.load('border.pt',weights_only=True)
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
 for j in range(4):
  h=(z[:,j]-bias[j])@torch.linalg.pinv(w[j]).T
  mask=margins[:,j]<2
  def auc(x,m):
   return (x[m,None]>x[~m]).float().mean((0,1))
  n=len(h)//2
  train=auc(h[:n],mask[:n])
  test=auc(h[n:],mask[n:])
  k=(train-.5).abs().argmax()
  print(j,len(h[mask]),int(k),round(train[k].item(),3),round(test[k].item(),3),round(h.min().item(),3))
