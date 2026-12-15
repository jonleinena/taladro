import torch,subprocess
from libreyolo import LibreYOLO
torch.set_num_threads(2)
w=LibreYOLO(subprocess.check_output(['taladro','weights'],text=True).strip(),size='s',device='cpu')
m=w.model.eval()
for n,c in m.neck.named_modules():
 if isinstance(c,torch.nn.Conv2d) and c.kernel_size==(1,1):
  a=c.weight.detach().flatten(1)
  s=torch.linalg.svdvals(a)
  r=s[:-1]/s[1:]
  print(n,list(a.shape),*[round(float(x),4) for x in (s[0],s[len(s)//2],s[-1],r[len(s)//2:].max())])
