import torch,json,random,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import batched_nms,box_iou
from PIL import Image
torch.set_num_threads(1)
m=LibreYOLO('/work/weights/6e7452e2d56fe767ea2dc4ea8f2fbe136df9b38292ffb5734f25d2adebfce39c.pt',size='s',device='cpu').model.eval()
d=json.load(open('/data/coco/splits/calib.json'))
cats={x['id']:i for i,x in enumerate(d['categories'])}
gt={x['id']:[] for x in random.Random(818).sample(d['images'],6500)}
for a in d['annotations']:
 if a['image_id'] in gt and not a['iscrowd']:
  x,y,w,h=a['bbox']
  gt[a['image_id']].append([x,y,x+w,y+h,cats[a['category_id']]])
del d
rows=[]
steps=[(0,0,0,-.008),(0,0,0,-.009),(1,-.005,-.002,-.008),(2,0,.02,0),(0,0,0,-.007),(1,-.004,-.002,-.006),(0,0,0,-.008),(2,-.005,.001,-.008),(2,0,.012,0),(2,0,0,-.004)]
counts=torch.zeros(80,dtype=torch.long)
thresholds=torch.arange(.5,.96,.05)
bits=2**torch.arange(10)
features=[]
for tower in m.head.class_convs:
 tower[2].register_forward_hook(lambda mod,inp,out:features.append(out[0].flatten(1).mean(0)))
with torch.no_grad():
 for j,(id,g) in enumerate(gt.items()):
  features.clear()
  x,r=preprocess_numpy(np.asarray(Image.open(f'/data/coco/train2017/{id:012}.jpg').convert('RGB')))
  p=m(torch.tensor(x)[None])['predictions'][0].T
  v,c=p[:,4:].max(1)
  k=torch.where(v>.009)[0]
  boxes=p[k,:4]/r
  c=c[k]
  z=torch.logit(v[k])
  level=(k>=6400).long()+(k>=8000).long()
  mean=torch.cat(features)[k]
  g=torch.tensor(g).reshape(-1,5)
  # Reverse the class affine transformations since agent-3 21bd838.
  original=z.clone()
  for i,a,b,h in reversed(steps):
   t=level==i
   prior=(mean[t]-b-h*(17+i))/(1+a+h)
   original[t]=(original[t]-b-h*(prior+17+i))/(1+a)
   mean[t]=prior
  for variant,score in enumerate([z,original,*[torch.where(level==i,original,z) for i in range(3)]]):
   idx=batched_nms(boxes,score,c,.6)[:300]
   idx=idx[score[idx]>-4.59512]
   iou=box_iou(boxes[idx],g[:,:4])*(c[idx,None]==g[:,4])
   used=torch.zeros(len(g),10,dtype=torch.bool)
   for a,q in zip(idx,iou):
    mask=0
    if len(g) and q.max()>=.5:
     best,h=q[:,None].expand(-1,10).masked_fill(used,-1).max(0)
     valid=best>=thresholds
     used[h[valid],torch.arange(10)[valid]]=True
     mask=int((valid*bits).sum())
    rows.append([j,variant,int(c[a]),float(score[a]),mask,int(level[a]),int(k[a])])
  counts+=torch.bincount(g[:,4].long(),minlength=80)
  if j%250==249:
   np.savez('replay%d.npz'%j,rows=rows,counts=counts.numpy())
   rows.clear()
   print(j,flush=True)
