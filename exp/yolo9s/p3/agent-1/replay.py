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
# Calibration diagnostic only. Max class per anchor, score cutoff .02, unique greedy matching.
bins=torch.arange(16)
sign=torch.tensor([-1,-1,1,1])
levels=torch.repeat_interleave(torch.arange(3),torch.tensor([6400,1600,400]))
vec,mu=torch.load("signal.pt",weights_only=True)
variants=['parent','left','conditional']
rows={key:[] for key in variants}
def evaluate(x,s,c,g):
 keep=batched_nms(x,s,c,.6)[:300]
 x=torch.minimum(x.clamp(min=0),torch.tensor([i["width"],i["height"]]*2)*r)
 result=torch.zeros(len(keep),10)
 if len(g) and len(keep):
  q=box_iou(x[keep],g[:,:4])*(c[keep,None]==g[:,4])
  # Each detection claims its best GT if still available at that threshold.
  v,j=q.max(1)
  for ind in j[v>=.5].unique():
   hit=(v[j==ind,None]>=torch.arange(10)*.05+.5).float()
   result[j==ind]=hit*(hit.cumsum(0)==1)
 return torch.cat([s[keep,None],c[keep,None],result],1),keep
def report(k):
 print('images',k)
 ref=None
 for name,series in rows.items():
  detections=torch.cat([a for a,_,_ in series])
  hits=detections[:,2:].sum(0)
  # Sum of precision at hits, per class, normalized by GT count
  ap=[]
  for cls in range(80):
   h=detections[detections[:,1]==cls]
   h=h[h[:,0].argsort(descending=True),2:]
   if counts[cls]:
    prec=h.cumsum(0)/torch.arange(1,len(h)+1)[:,None]
    ap.append((prec.flip(0).cummax(0).values.flip(0)*h).sum(0)/counts[cls])
  score=torch.stack(ap).mean()
  if ref is None:ref=(score,hits)
  print(name,round(score.item(),7),round((score-ref[0]).item()*1e5,2),(hits-ref[1]).tolist(),sum(ch for _,ch,_ in series),sum(net for _,_,net in series))
counts=torch.zeros(80)
excluded={i['id'] for i in random.Random(22491).sample(data['images'],9600)}
for k,i in enumerate(random.Random(791).sample([a for a in data['images'] if a['id'] not in excluded],13000),1):
 x,r=preprocess_numpy(cv2.imread('/data/coco/train2017/'+i['file_name'])[:,:,::-1])
 out=m(torch.from_numpy(x)[None])
 p=out['predictions'][0].T
 s,c=p[:,4:].max(1)
 ix=torch.where(s>.02)[0]
 s,c=s[ix],c[ix]
 g=torch.tensor(gt.get(i['id'],[])).float().reshape(-1,5)
 g[:,2:4]+=g[:,:2]; g[:,:4]*=r
 counts+=g[:,4].long().bincount(minlength=80)
 z=torch.cat([a.flatten(2) for a in out['raw_outputs']],2)[0,:64].T[ix].reshape(-1,4,16)
 lev=levels[ix]
 stride=(8<<lev)[:,None]
 d=(z.softmax(2)*bins).sum(2)
 signal=z[:,0]@vec.float()-mu.float()
 for name in variants:
  x=p[ix,:4].clone()
  if name!='parent':
   take=lev==2
   slope=-.021 if name=='left' else .01*(signal[take,None]-.5)
   dist=((z[take,0]+slope*bins).softmax(1)*bins).sum(1)
   x[take,0]-=32*(dist-d[take,0])
  det,keep=evaluate(x,s,c,g)
  if name=='parent':base=set(keep.tolist())
  rows[name].append((det,len(base.symmetric_difference(keep.tolist())),len(keep)-len(base)))
 if k%1000==0:report(k)
