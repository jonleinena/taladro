import torch,json,random,cv2,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import box_iou,batched_nms
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.set_grad_enabled(False)
w=LibreYOLO('/work/weights/LibreYOLO9s.pt',size='s',device='cpu')
m=w.model.eval()
print(getattr(w,'letterbox_pad',None))
data=json.load(open('/data/coco/splits/calib.json'))
classes=sorted(c['id'] for c in data['categories'])
gt={}
for a in data['annotations']:
 if not a['iscrowd']:gt.setdefault(a['image_id'],[]).append([*a['bbox'],classes.index(a['category_id'])])
stats={}
def hook(b,x):
 v,u=torch.var_mean(x[0],(0,2,3),unbiased=False)
 stats[b]=stats.get(b,0)+torch.stack([u,v+u*u])
for n,b in m.neck.named_modules():
 if isinstance(b,torch.nn.BatchNorm2d):b.register_forward_pre_hook(hook)
rows=[]
for k,i in enumerate(random.Random(42).sample(data['images'],256),1):
 x,r=preprocess_numpy(cv2.imread('/data/coco/train2017/'+i['file_name'])[:,:,::-1])
 out=m(torch.from_numpy(x)[None])
 if k in [64,256]:
  print(k)
  moments={}
  for n,b in m.neck.named_modules():
   if b in stats:
    u,v=stats[b]/k
    d=(u-b.running_mean)/(b.running_var+.00001).sqrt()
    t=((v-u*u)/(b.running_var+.00001)).sqrt()
    moments[n]=(u,v-u*u)
    print(n,*[round(float(a),3) for a in (d.square().mean().sqrt(),t.median(),t.min(),t.max())])
  torch.save(moments,'neck.pt')
