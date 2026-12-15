import torch,json,random,cv2,numpy as np
from libreyolo import LibreYOLO
from libreyolo.preprocess.yolo9 import preprocess_numpy
from torchvision.ops import box_iou,batched_nms
torch.set_num_threads(2)
cv2.setNumThreads(1)
torch.set_grad_enabled(False)
w=LibreYOLO(__import__('os').environ.get('CHECKPOINT','/work/weights/LibreYOLO9s.pt'),size='s',device='cpu')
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
for n,b in m.head.named_modules():
 if isinstance(b,torch.nn.BatchNorm2d):b.register_forward_pre_hook(hook)
rows=[]
for k,i in enumerate(random.Random(22491).sample(data['images'],9600)[600:],1):
 x,r=preprocess_numpy(cv2.imread('/data/coco/train2017/'+i['file_name'])[:,:,::-1])
 out=m(torch.from_numpy(x)[None])
 p=out['predictions'][0].T
 s,c=p[:,4:].max(1)
 ix=torch.where(s>.08)[0]
 ix=ix[batched_nms(p[ix,:4],s[ix],c[ix],.6)]
 if i['id'] in gt and len(ix):
  g=torch.tensor(gt[i['id']]).float()
  g[:,2:4]+=g[:,:2]; g[:,:4]*=r
  q,j=(box_iou(p[ix,:4],g[:,:4])*(c[ix,None]==g[:,4])).max(1)
  j=j[q>.4]; ix=ix[q>.4]
  z=torch.cat([a.flatten(2) for a in out['raw_outputs']],2)[0,:64].T[ix]
  rows.append(torch.cat([ix[:,None],s[ix,None],p[ix,:4],g[j,:4],z,torch.tensor([[i["width"]*r,i["height"]*r,k]]).expand(len(ix),3)],1))
 if k%500==0:
  print(k)
  torch.save(torch.cat(rows),'leader.pt')
  for n,b in m.head.named_modules():
   if b in stats:
    u,v=stats[b]/k
    d=(u-b.running_mean)/(b.running_var+.00001).sqrt()
    t=((v-u*u)/(b.running_var+.00001)).sqrt()
    h=b.weight.abs().argmax()
    print(n,*[round(float(a),3) for a in (d.square().mean().sqrt(),t.median(),t.min(),t.max(),b.weight[h],d[h],t[h])])
