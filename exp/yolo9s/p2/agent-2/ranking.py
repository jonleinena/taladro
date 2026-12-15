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
imgs=random.Random(890).sample(ds["images"],int(sys.argv[1]))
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
def run():
 rows=collections.defaultdict(list)
 w=m.neck.elan_down2.conv1.conv.weight
 with torch.inference_mode():
  orig=w.clone()
  for i,im in enumerate(imgs):
   f=m.backbone(inp(im))
   p3,p4,p5=m.neck(*f)
   base=m.head([p3,p4,p5])[0][0]
   rows['parent']+=detect(base,im)
   x=torch.cat([m.neck.down2(p4),f[2]],1)
   for sign in (1,-1):
    w[:,:128]*=1+sign*.025
    w[:,128:]*=1-sign*.025
    variant=m.head([p3,p4,m.neck.elan_down2(x)])[0][0]
    rows[str(sign)]+=detect(variant,im)
    w.copy_(orig)
   if (i+1)%100==0: print('progress',i+1,flush=True)
   if (i+1)%400==0:
    for key,items in rows.items():
     print('metrics',i+1,key,score(items,imgs[i-399:i+1]),flush=True)
    rows.clear()
run()
