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
x=torch.stack(list(map(inp,imgs[:8] if len(sys.argv)==1 else imgs[8:12])))
if len(sys.argv)>1:
 y=b(x)
 runpy.run_path(sys.argv[1])['edit'](m,None)
 print([float((a-c).norm()/a.norm()) for a,c in zip(y,b(x))])
else:
 def hook(name):
  def f(l,args):
   z=args[0];v,u=torch.var_mean(z,(0,2,3));s=v.sqrt();w=l.conv.weight.flatten(2).square().sum((0,2)).sqrt()
   print(name,s.median().item(),[(int(i),round(float(s[i]),5),round(float(u[i]),6),round(float(w[i]/w.median()),2)) for i in s.argsort()[:5]])
  return f
 for n,l in b.named_modules():
  if hasattr(l,'bn') and hasattr(l,'conv') and n.startswith(('elan2','down3')) and l.conv.groups==1:l.register_forward_pre_hook(hook(n))
 b(x)
