import torch,subprocess
from libreyolo import LibreYOLO
torch.set_num_threads(2)
w=LibreYOLO(subprocess.check_output(['taladro','weights'],text=True).strip(),size='s',device='cpu')
m=w.model.eval()
import json,cv2,random
imgs=random.Random(42).sample(json.load(open('/data/coco/splits/calib.json'))['images'],32)
def inp(im):
 x=cv2.imread('/data/coco/train2017/'+im['file_name'])
 from libreyolo.preprocess.yolo9 import preprocess_numpy
 return torch.from_numpy(preprocess_numpy(x[:,:,::-1],letterbox_pad=w.letterbox_pad)[0])[None]
import collections,sys
from torchvision.ops import box_iou,nms
ds=json.load(open('/data/coco/splits/calib.json'))
classes=sorted(c['id'] for c in ds['categories'])
gt=collections.defaultdict(list)
for ann in ds['annotations']:
 if not ann['iscrowd']:
  gt[ann['image_id']].append(ann)
imgs=random.Random(1703).sample(ds["images"],int(sys.argv[1]))
def truth(im):
 h,b=im['height'],im['width']; r=640/max(h,b)
 a=gt[im['id']]
 box=torch.tensor([v['bbox'] for v in a])*r
 box[:,2:]+=box[:,:2]
 return box,torch.tensor([classes.index(v['category_id']) for v in a])
import numpy as np
cv2.setNumThreads(1)
paths=[]
for block in ['up1','up2','down1','down2']:
 for tail in ['conv1','conv4','conv2.0.conv3','conv3.0.conv3']:
  name='neck.elan_'+block+'.'+tail+'.conv'
  weight=m.get_submodule(name).weight
  split={'up1':256,'up2':192,'down1':96,'down2':128}[block] if tail=='conv1' else weight.shape[1]//2
  print(name,split,weight.shape[1],flush=True)
  bounds=([0,split,weight.shape[1]] if tail!='conv4' else [0,split//2,split,3*split//2,2*split])
  for start,end in zip(bounds,bounds[1:]):
   print('slice',name,start,end,flush=True)
   paths.append((name,weight,start,end))
def measure(y,b,c):
 s,l=y[4:].max(0)
 k=torch.where(s>.001)[0]
 a=y[:4].T
 t=k[nms(a[k]+l[k,None]*1500,s[k],.6)[:300]]
 iou=(box_iou(a[t],b)*(l[t,None]==c)).amax(1)
 return t,l[t],iou
with torch.inference_mode():
 totals=np.zeros((len(paths),3))
 for j,im in enumerate(imgs):
  if gt[im['id']]:
   b,c=truth(im)
   f=m.backbone(inp(im))
   def predict():return m.head(list(m.neck(*f)))[0][0]
   y=predict()
   t,l,iou=measure(y,b,c)
   for i,(name,p,start,end) in enumerate(paths):
    orig=p.clone()
    p[:,start:end]*=1.02

    z=predict()
    p.copy_(orig)
    delta=z[4+l,t]-y[4+l,t]
    qi=(box_iou(z[:4,t].T,b)*(l[:,None]==c)).amax(1)
    totals[i]+=[delta[iou<.3].sum(),delta[iou>.7].sum(),(qi-iou)[iou>.7].sum()]
  if (j+1)%48==0:
   print('group',j+1,totals,flush=True)
   np.save('single'+str(j+1),totals)
   totals.fill(0)
