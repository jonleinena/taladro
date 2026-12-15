import torch,json,random,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import batched_nms,box_iou
from PIL import Image
torch.set_num_threads(1)
m=LibreYOLO('/work/weights/ed74c69a5f8e055d3b31c821eedf3732442af6127290e725624d5062aa9b733d.pt',size='s',device='cpu').model.eval()
d=json.load(open('/data/coco/splits/calib.json'))
cats={x['id']:i for i,x in enumerate(d['categories'])}
gt={x['id']:[] for x in random.Random(206).sample(d['images'],1000)}
for a in d['annotations']:
 if a['image_id'] in gt and not a['iscrowd']:
  x,y,w,h=a['bbox']
  gt[a['image_id']].append([x,y,x+w,y+h,cats[a['category_id']]])
del d
import copy
n=copy.deepcopy(m)
with torch.no_grad():
 w=n.neck.elan_down1.conv1.conv.weight
 w[:,:96].mul_(1.025)
 w[:,96:].mul_(.975)
 def measure(p,g,r):
  v,c=p[:,4:].max(1)
  k=torch.where(v>.001)[0]
  b=p[:,:4]/r
  k=k[batched_nms(b[k],v[k],c[k],.6)][:300]
  iou=box_iou(b[k],g[:,:4])*(c[k,None]==g[:,4])
  best=iou.max(1).values if len(g) else v[k]*0
  covered=iou.max(0).values if len(k) else g[:,0]*0
  return np.array([v[k][best<.3].sum(),v[k][best>=.5].sum(),(covered>=.5).sum(),(covered>=.75).sum(),covered.sum(),len(g)],float)
 rows=[]
 for j,(id,g) in enumerate(gt.items()):
  x,r=preprocess_numpy(np.asarray(Image.open(f'/data/coco/train2017/{id:012}.jpg').convert('RGB')))
  g=torch.tensor(g).reshape(-1,5)
  rows.append([measure(net(torch.tensor(x)[None])['predictions'][0].T,g,r) for net in [m,n]])
  if j%50==49:
   base,alt=np.array(rows).transpose(1,0,2)
   print(j+1,'base',base.sum(0).round(3),'delta',(alt-base).sum(0).round(3),'se',((alt-base).std(0)*len(base)**.5).round(3),flush=True)
