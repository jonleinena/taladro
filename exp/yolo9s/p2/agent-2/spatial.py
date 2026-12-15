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
import collections,sys
from torchvision.ops import box_iou,nms
ds=json.load(open('/data/coco/splits/calib.json'))
classes=sorted(c['id'] for c in ds['categories'])
gt=collections.defaultdict(list)
for ann in ds['annotations']:
 if not ann['iscrowd']:
  gt[ann['image_id']].append(ann)
imgs=random.Random(849).sample([im for im in ds['images'] if gt[im['id']]],int(sys.argv[1]))
def truth(im):
 h,b=im['height'],im['width']; r=640/max(h,b)
 a=gt[im['id']]
 box=torch.tensor([v['bbox'] for v in a])*r
 box[:,2:]+=box[:,:2]
 box+=torch.tensor([(640-round(b*r))//2,(640-round(h*r))//2]*2)
 return box,torch.tensor([classes.index(v['category_id']) for v in a])
def measure(y,boxes,cl):
 a=y[:4].T
 s,c=y[4:].max(0)
 k=torch.where(s>.01)[0]
 t=k[nms(a[k]+c[k,None]*1500,s[k],.6)[:300]]
 iou=box_iou(boxes,a[t])*(cl[:,None]==c[t])
 if not len(t): return [0.]*6
 v=iou.max(1).values
 q=iou.max(0).values
 return [float(v.sum()),float((v>.75).sum()),float((s[t]*q).sum()),float((s[t]*(1-q)).sum()),float((s[t]*(q<.3)).sum()),float(len(boxes))]
def variants():
 for n in ['down1','down2']:
  w=getattr(m.neck,n).conv.conv.weight
  orig=w.clone()
  v=torch.tensor([1.,-2.,1.])/6**.5
  p=torch.eye(3)-v.outer(v)
  for name,new in [('smooth',p@orig@p),('detail',2*orig-orig.mean((-1,-2),keepdim=True))]:
   w.lerp_(new,.08 if name=='smooth' else .025)
   yield n+name
   w.copy_(orig)
def run():
 results=collections.defaultdict(list)
 with torch.inference_mode():
  for i,im in enumerate(imgs):
   boxes,cl=truth(im)
   f=m.backbone(inp(im))
   def get():
    return m.head(m.neck(*f))[0][0]
   base=get()
   s,c=base[4:].max(0)
   k=torch.where(s>.1)[0]
   idx=k[nms(base[:4,k].T+c[k,None]*1500,s[k],.6)]
   if not len(idx):continue
   q,g=(box_iou(boxes,base[:4,idx].T)*(cl[:,None]==c[idx])).max(0)
   def metrics(y):
    v=box_iou(boxes,y[:4,idx].T)[g,torch.arange(len(idx))]
    p=y[4+c[idx],idx]
    return torch.tensor(measure(y,boxes,cl)+[float(v[q>.5].sum()),float((p[q>.5]).sum()),float(p[q<.3].sum()),float((q>.5).sum())])
   ref=metrics(base)
   results['base'].append(ref)
   for n in variants():
    results[n].append(metrics(get())-ref)
   if (i+1)%64==0 or i+1==len(imgs):
    print(i+1,flush=True)
    for n,rows in results.items():
     a=torch.stack(rows)
     print(n,[round(float(x),4) for x in a.sum(0)],'iou se',round(float(a[:,6].norm()),4),flush=True)
if __name__=='__main__':run()
