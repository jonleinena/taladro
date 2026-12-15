import torch,json,random,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import batched_nms,box_iou
from PIL import Image
torch.set_num_threads(2)
m=LibreYOLO('/work/weights/LibreYOLO9s.pt',size='s',device='cpu').model.eval()
d=json.load(open('/data/coco/splits/calib.json'))
cats={x['id']:i for i,x in enumerate(d['categories'])}
gt={x['id']:[] for x in random.Random(42).sample(d['images'],6000)}
for a in d['annotations']:
 if a['image_id'] in gt and not a['iscrowd']:
  x,y,w,h=a['bbox']
  gt[a['image_id']].append([x,y,x+w,y+h,cats[a['category_id']]])
del d
rows=[]
with torch.no_grad():
 for j,(id,g) in enumerate(gt.items()):
  if not g:continue
  x,r=preprocess_numpy(np.asarray(Image.open(f'/data/coco/train2017/{id:012}.jpg').convert('RGB')))
  p=m(torch.tensor(x)[None])['predictions'][0].T
  v,c=p[:,4:].max(1)
  k=torch.where(v>.04)[0]
  b=p[:,:4]/r
  k=k[batched_nms(b[k],v[k],c[k],.6)]
  g=torch.tensor(g)
  iou=box_iou(b[k],g[:,:4])*(c[k,None]==g[:,4])
  for a,q in zip(k,iou):
   rows.append([int(c[a]),int(a>=6400)+int(a>=8000),float(v[a]),float((q.max()>=torch.arange(.5,.96,.05)).float().mean())])
   if q.max()>=.5:iou[:,q.argmax()]=0
  if j%100==99 or j==599:
   np.save('quality.npy',rows)
   _,l,v,u=np.array(rows).T
   print(j,flush=True)
   for i in range(3):
    print(i,[(len(t),round(u[t].mean(),3)) for a,b in zip([.04,.15,.35,.55,.75],[.15,.35,.55,.75,1]) for t in [np.where((l==i)&(v>=a)&(v<b))[0]]],flush=True)
