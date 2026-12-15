import torch,json,random,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import batched_nms,box_iou
from PIL import Image
torch.set_num_threads(2)
m=LibreYOLO('/work/weights/6e7452e2d56fe767ea2dc4ea8f2fbe136df9b38292ffb5734f25d2adebfce39c.pt',size='s',device='cpu').model.eval()
d=json.load(open('/data/coco/splits/calib.json'))
cats={x['id']:i for i,x in enumerate(d['categories'])}
gt={x['id']:[] for x in random.Random(972).sample(d['images'],5000)}
for a in d['annotations']:
 if a['image_id'] in gt and not a['iscrowd']:
  x,y,w,h=a['bbox']
  gt[a['image_id']].append([x,y,x+w,y+h,cats[a['category_id']]])
del d
rows=[]
features=[]
for tower in m.head.class_convs:
 tower[2].register_forward_hook(lambda mod,inp,out:features.append(out[0].flatten(1).mean(0)))
with torch.no_grad():
 for j,(id,g) in enumerate(gt.items()):
  features.clear()
  x,r=preprocess_numpy(np.asarray(Image.open(f'/data/coco/train2017/{id:012}.jpg').convert('RGB')))
  p=m(torch.tensor(x)[None])['predictions'][0].T
  v,c=p[:,4:].max(1)
  k=torch.where(v>.012)[0]
  b=p[:,:4]/r
  k=k[batched_nms(b[k],v[k],c[k],.6)][:300]
  g=torch.tensor(g).reshape(-1,5)
  iou=box_iou(b[k],g[:,:4])*(c[k,None]==g[:,4])
  thresholds=torch.arange(.5,.96,.05)
  used=torch.zeros(len(g),10,dtype=torch.bool)
  signal=torch.cat(features)
  for a,q in zip(k,iou):
   if len(g):
    best,idx=q[:,None].expand(-1,10).masked_fill(used,-1).max(0)
    valid=best>=thresholds
    used[idx[valid],torch.arange(10)[valid]]=True
    quality=float(valid.float().mean())
   else:quality=0
   rows.append([j,int(c[a]),int(a>=6400)+int(a>=8000),float(torch.logit(v[a])),quality,float(signal[a])])
  if j%50==49:
   np.save('signal.npy',rows)
   print(j,len(rows),flush=True)
