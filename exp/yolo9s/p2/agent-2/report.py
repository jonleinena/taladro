import torch,subprocess
from libreyolo import LibreYOLO
torch.set_num_threads(2)
w=LibreYOLO(subprocess.check_output(['taladro','weights'],text=True).strip(),size='s',device='cpu')
m=w.model.eval()
import sys
for n,g in torch.load(__file__.replace('report.py','cal.py')+sys.argv[1]+'.pt').items():
 a=m.neck.get_submodule(n).weight.detach().flatten(1).double()
 g=g/g[-1,-1]; mu=g[:-1,-1]; g=g[:-1,:-1]
 cov=g-mu.outer(mu); sd=cov.diag().clamp_min(1e-16).sqrt()
 corr=cov/sd.outer(sd); corr.fill_diagonal_(0)
 i,j=divmod(int(corr.argmax()),len(mu))
 u,s,v=torch.linalg.svd(a,full_matrices=False)
 power=(v@cov@v.T).diag()*s.square()
 print(n,i,j,round(float(corr[i,j]),4),'std',round(float(sd[i]),3),round(float(sd[j]),3),'last/last8',*[format(float(power[-k:].sum()/power.sum()),'.2g') for k in (1,8)])
 if n=='elan_down2.conv3.0.conv3.conv':
  for p,q in [(103,114),(114,103)]:
   b=g[p,q]/g[q,q]
   print('pair',p,q,float(corr[p,q]),'gain',float(b),'mean error',float(mu[p]-b*mu[q]),'fraction RMS',float(((g[p,p]-b*g[p,q])*a[:,p].square().sum()/(a@g@a.T).trace()).sqrt()))
