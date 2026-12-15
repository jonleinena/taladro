import torch,subprocess
from libreyolo import LibreYOLO
torch.set_num_threads(2)
w=LibreYOLO(subprocess.check_output(['taladro','weights'],text=True).strip(),size='s',device='cpu')
m=w.model.eval()
import json,cv2,random
imgs=random.Random(42).sample(json.load(open('/data/coco/splits/calib.json'))['images'],32)
def inp(im):
 x=cv2.imread('/data/coco/train2017/'+im['file_name'])
 h,b=x.shape[:2]; r=640/max(h,b)
 x=cv2.resize(x,(round(b*r),round(h*r)))
 h,b=x.shape[:2]
 x=cv2.copyMakeBorder(x,(640-h)//2,(641-h)//2,(640-b)//2,(641-b)//2,cv2.BORDER_CONSTANT,value=(114,)*3)
 return torch.tensor(x).permute(2,0,1).flip(0)[None].float()/255
data=[]
with torch.no_grad():
 col=m.neck.elan_up1.conv4.conv.weight[:,294]
 orig=col.clone()
 for im in imgs:
  f=m.backbone(inp(im))
  def pred():
   return m.head(m.neck(*f))[0][0,4:].amax(0)
  a=pred()
  col.mul_(.75)
  b=pred()
  col.copy_(orig)
  h,w=im['height'],im['width']
  z=[]
  for k in [80,40,20]:
   y,x=torch.meshgrid((torch.arange(k)+.5)/k-.5,(torch.arange(k)+.5)/k-.5,indexing='ij')
   z.append(torch.minimum(h/max(h,w)/2-y.abs(),w/max(h,w)/2-x.abs()).flatten())
  data.append(torch.stack([torch.cat(z),a,b]))
z,a,b=torch.cat(data,1)
for mask in (z<0,(z>=0)&(z<.04),z>=.04):
 for t in [0,.001,.1]:
  q=mask&(a>=t)
  print(t,int(q.sum()),float(a[q].sum()),float(b[q].sum()),float((b[q]-a[q]).abs().sum()))
