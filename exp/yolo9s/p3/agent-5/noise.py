import torch,json,cv2,subprocess,sys,runpy
from libreyolo import LibreYOLO
torch.set_num_threads(2)
torch.set_grad_enabled(False)
m=LibreYOLO(subprocess.check_output(['taladro','weights'],text=True).strip(),size='s',device='cpu').model.eval()
b=m.backbone
def inp(i):
 x=cv2.imread('/data/coco/train2017/'+i['file_name'])
 h,w=x.shape[:2];r=640/max(h,w);h,w=round(h*r),round(w*r)
 return torch.tensor(cv2.copyMakeBorder(cv2.resize(x,(w,h)),(640-h)//2,(641-h)//2,(640-w)//2,(641-w)//2,0,value=(114,)*3)).permute(2,0,1).flip(0)/255
imgs=json.load(open('/data/coco/splits/calib.json'))['images']
torch.manual_seed(7)
stats={}
def hook(n):
 def f(l,args):
  a,c=args[0].chunk(2)
  s,u=torch.std_mean(a,(0,2,3))
  noise=(a-c).square().mean((0,2,3)).sqrt()/s.clamp_min(.00001)
  w=l.conv.weight.flatten(2).square().sum((0,2)).sqrt()
  stats.setdefault(n,[]).append(torch.stack([s/s.median(),u,noise/noise.median(),w/w.median()]))
 return f
for n,l in b.named_modules():
 if hasattr(l,'bn') and hasattr(l,'conv') and n.startswith(('conv1','elan1','elan2','elan3')) and not n.endswith('conv4'):l.register_forward_pre_hook(hook(n))
for i in [16,20,24,28]:
 x=torch.stack(list(map(inp,imgs[i:i+4])))
 b(torch.cat([x,(x+torch.randint_like(x,-1,2)/255).clamp(0,1)]))
rows=[]
for n,arr in stats.items():
 s,u,r,w=torch.stack(arr).mean(0)
 lo=torch.stack(arr)[:,2].amin(0)
 for i in range(len(s)):
  if s[i]<.8 and w[i]>.8 and lo[i]>1.1:rows.append((round(float(lo[i]),2),n,i,round(float(u[i]),6),round(float(s[i]),2)))
for row in sorted(rows,reverse=True)[:16]:print(row)
