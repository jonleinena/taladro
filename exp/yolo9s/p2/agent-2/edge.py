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
imgs=random.Random(1291).sample([im for im in ds['images'] if gt[im['id']]],int(sys.argv[1]))
def truth(im):
 h,b=im['height'],im['width']; r=640/max(h,b)
 a=gt[im['id']]
 box=torch.tensor([v['bbox'] for v in a])*r
 box[:,2:]+=box[:,:2]
 return box,torch.tensor([classes.index(v['category_id']) for v in a])
def coverage(y):
 s,c=y[4:].max(0)
 k=torch.where(s>.001)[0]
 a=y[:4].T
 t=k[nms(a[k]+c[k,None]*1500,s[k],.6)[:300]]
 if not len(t):return torch.zeros(len(boxes))
 a=a[t].clone()
 a[:,::2].clamp_(0,b*r)
 a[:,1::2].clamp_(0,h*r)
 return (box_iou(boxes,a)*(cl[:,None]==c[t])).amax(1)
with torch.inference_mode():
 kernel=m.neck.elan_down1.conv1.conv.weight
 orig=kernel.clone()
 totals=torch.zeros(2,2,4,dtype=torch.long)
 for i,im in enumerate(imgs):
  boxes,cl=truth(im)
  h,b=im['height'],im['width']
  r=640/max(h,b)
  edge=((b<h)&(b*r-boxes[:,2]<16))|((h<b)&(h*r-boxes[:,3]<16))
  f=m.backbone(inp(im))
  kept=coverage(m.head(m.neck(*f))[0][0])
  kernel[:,:96].div_(1.025)
  kernel[:,96:].div_(.975)
  old=coverage(m.head(m.neck(*f))[0][0])
  kernel.copy_(orig)
  for j,mask in enumerate([edge,~edge]):
   for l,threshold in enumerate([.5,.75]):
    code=(kept[mask]>=threshold).long()+2*(old[mask]>=threshold).long()
    totals[j,l]+=torch.bincount(code,minlength=4)
  if (i+1)%100==0: print(i+1,totals.tolist(),flush=True)
