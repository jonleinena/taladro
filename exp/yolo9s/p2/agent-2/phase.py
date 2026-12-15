import torch,subprocess
from libreyolo import LibreYOLO
torch.set_num_threads(2)
w=LibreYOLO(subprocess.check_output(['taladro','weights'],text=True).strip(),size='s',device='cpu')
m=w.model.eval()
for n,c in m.neck.named_modules():
 if isinstance(c,torch.nn.Conv2d) and c.stride==(2,2):
  a=c.weight.detach().flatten(0,1)
  print(n,c.weight.shape,a.square().mean(0))
  print(torch.fft.fft2(a,s=(4,4)).abs().square().mean(0))
