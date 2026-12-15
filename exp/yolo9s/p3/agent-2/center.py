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
imgs=random.Random(4907).sample(ds["images"],int(sys.argv[1]))
def truth(im):
 h,b=im['height'],im['width']; r=640/max(h,b)
 a=gt[im['id']]
 box=torch.tensor([v['bbox'] for v in a])*r
 box[:,2:]+=box[:,:2]
 return box,torch.tensor([classes.index(v['category_id']) for v in a])
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import numpy as np
ids={im['id'] for im in imgs}
ann=[v for v in ds['annotations'] if v['image_id'] in ids]
ds['annotations']=ann
ds['images']=imgs
gt.clear()
coco=COCO()
coco.dataset=ds
coco.createIndex()
def detect(y,im):
 s,c=y[4:].max(0)
 k=torch.where(s>.001)[0]
 a=y[:4].T
 t=k[nms(a[k]+c[k,None]*1500,s[k],.6)[:300]]
 h,b=im['height'],im['width']
 boxes=a[t]*(max(h,b)/640.)
 boxes[:,::2].clamp_(0,b)
 boxes[:,1::2].clamp_(0,h)
 boxes[:,2:]-=boxes[:,:2]
 return [dict(image_id=im['id'],category_id=classes[j],bbox=box,score=p) for box,j,p in zip(boxes.tolist(),c[t].tolist(),s[t].tolist())]
def score(rows,part):
 ev=COCOeval(coco,coco.loadRes(rows),'bbox')
 ev.params.imgIds=[im['id'] for im in part]
 ev.params.areaRng=ev.params.areaRng[:1]
 ev.params.maxDets=[100]
 ev.evaluate()
 ev.accumulate()
 p=ev.eval['precision'][:,:,:,0,0]
 r=ev.eval['recall'][:,:,0,0]
 avg=lambda x: float(x[x>=0].mean())
 return [avg(p),avg(p[0]),avg(p[5]),avg(r)] 
from rank import paths
cv2.setNumThreads(1)
rows=collections.defaultdict(list)
with torch.inference_mode():
 layer=m.neck.elan_up1.conv2[0].conv3
 p=layer.conv.weight
 bn=layer.bn
 orig=p.clone()
 mu=bn.running_mean.clone()
 var=bn.running_var.clone()
 moments=[]
 def collect(mod,args,out):
  x=args[0]
  delta=torch.nn.functional.conv2d(x[:,:48],p[:,:48])*2-out
  moments.append(torch.stack([v.mean((0,2,3)) for v in (out,delta,out.square(),delta.square(),out*delta)]))
 hook=layer.conv.register_forward_hook(collect)
 for im in random.Random(50).sample(imgs,96):m.neck(*m.backbone(inp(im)))
 hook.remove()
 u,d,v,q,c=torch.stack(moments).mean(0)
 v-=u*u
 q-=d*d
 c-=u*d
 for j,im in enumerate(imgs):
  f=m.backbone(inp(im))
  for i in [-1,0,1,2,3]:
   if i>=0:
    r=.02 if i!=3 else .01
    p[:,:48].mul_(1+r); p[:,48:].mul_(1-r)
    scale=((v+2*r*c+r*r*q)/v).sqrt() if i>=2 else 1
    if i>0:
     bn.running_mean.copy_(u+r*d+(mu-u)*scale)
     bn.running_var.copy_((var+bn.eps)*scale**2-bn.eps)
   y=m.head(list(m.neck(*f)))[0][0]
   rows[i]+=detect(y,im)
   p.copy_(orig)
   bn.running_mean.copy_(mu)
   bn.running_var.copy_(var)
  if (j+1)%400==0:
   for key,items in rows.items():
    print('metrics',j+1,key,score(items,imgs[j-399:j+1]),flush=True)
   rows.clear()
