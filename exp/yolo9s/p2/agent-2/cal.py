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
stats={}
def hook(n):
 def get(c,args):
  x=args[0].movedim(1,-1).reshape(-1,c.in_channels).double()
  x=torch.cat([x,x[:,:1]*0+1],1)
  stats[n]=stats.get(n,0)+x.T@x
 return get
with torch.no_grad():
 for n,c in m.neck.named_modules():
  if n.endswith('.conv') and (n.count('.')==2 or n.endswith('.0.conv3.conv')) and c.kernel_size==(1,1):
   c.register_forward_pre_hook(hook(n))
 for i,im in enumerate(imgs):
  m(inp(im))
  if i in (7,31):
   torch.save(stats,__file__+str(i)+'.pt')
   print(i,flush=True)
