import torch,json,random,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import batched_nms,box_iou
from PIL import Image
torch.set_num_threads(1)
m=LibreYOLO('/work/weights/ea6d507e1380d71ae49215af76134d5a85f5713c0738d1a14028f82f704fc945.pt',size='s',device='cpu').model.eval()
d=json.load(open('/data/coco/splits/calib.json'))
cats={x['id']:i for i,x in enumerate(d['categories'])}
gt={x['id']:[] for x in random.Random(419).sample(d['images'],7500)}
for a in d['annotations']:
 if a['image_id'] in gt and not a['iscrowd']:
  x,y,w,h=a['bbox']
  gt[a['image_id']].append([x,y,x+w,y+h,cats[a['category_id']]])
del d
rows=[]
features=[]
for tower in m.head.class_convs:
 tower[2].register_forward_hook(lambda mod,inp,out:features.append(out[0].flatten(1)))
with torch.no_grad():
 for j,(id,g) in enumerate(gt.items()):
  features.clear()
  x,r=preprocess_numpy(np.asarray(Image.open(f'/data/coco/train2017/{id:012}.jpg').convert('RGB')))
  p=m(torch.tensor(x)[None])['predictions'][0].T
  v,c=p[:,4:].max(1)
  k=torch.where(v>.01)[0]
  b=p[:,:4]/r
  g=torch.tensor(g).reshape(-1,5)
  b,c,z=b[k],c[k],torch.logit(v[k])
  level=(k>=6400).long()+(k>=8000).long()
  quality=(box_iou(b,g[:,:4])*(c[:,None]==g[:,4])).amax(1) if len(g) else torch.zeros_like(z)
  signal=torch.cat(features,1).mean(0)[k]+17+level
  def keep(x):
   return set(batched_nms(b,x,c,.6)[:300].tolist())
  base=keep(z)
  for i in range(3):
   for kind,val in enumerate([torch.ones_like(z),-signal]):
    for a in [-.02,.02]:
     alt=keep(z+a*val*(level==i))
     for sign,indices in [(1,alt-base),(-1,base-alt)]:
      for h in indices:
       rows.append([j,i,kind,a,sign,float(z[h]),float(quality[h]),int(level[h]),int(c[h])])
  if j%100==99:
   np.save('swaps.npy',rows)
   print(j,len(rows),flush=True)
