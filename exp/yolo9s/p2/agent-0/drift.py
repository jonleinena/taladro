"""Compare class logits at identical locations in base and adopted checkpoints."""
import torch,json,random,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import batched_nms
from PIL import Image
torch.set_num_threads(1)
paths=['LibreYOLO9s','f4ca0f5908922c72467522250ebc611ecec41709b7de388bcfc547d0069c79cc']
models=[LibreYOLO('/work/weights/'+p+'.pt',size='s',device='cpu').model.eval() for p in paths]
images=random.Random(101).sample(json.load(open('/data/coco/splits/calib.json'))['images'],800)
rows=[]
with torch.no_grad():
 for j,item in enumerate(images):
  x,_=preprocess_numpy(np.asarray(Image.open('/data/coco/train2017/'+item['file_name']).convert('RGB')))
  p,q=[m(torch.tensor(x)[None])['predictions'][0].T for m in models]
  v,c=p[:,4:].max(1)
  k=torch.where(v>.04)[0]
  k=k[batched_nms(p[k,:4],v[k],c[k],.6)]
  z=torch.logit(v[k])
  delta=torch.logit(q[k,c[k]+4])-z
  rows.extend(torch.stack([(k>=6400).float()+(k>=8000).float(),z,delta],1).tolist())
  if j%50==49:
   l,a,b=np.array(rows).T
   print(j,len(l))
   for i in range(3):
    t=l==i
    print(i,np.polyfit(a[t],b[t],1).round(4),np.std(b[t]).round(4),flush=True)
