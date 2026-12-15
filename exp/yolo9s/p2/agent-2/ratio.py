import torch,subprocess
from libreyolo import LibreYOLO
torch.set_num_threads(2)
w=LibreYOLO(subprocess.check_output(['taladro','weights'],text=True).strip(),size='s',device='cpu')
m=w.model.eval()
stats=torch.load(__file__.replace('ratio.py','pad.py.pt'))
for n in sorted(set(k[0] for k in stats)):
 a=m.neck.get_submodule(n).weight.detach().flatten(1).double()
 u,s,v=torch.linalg.svd(a,full_matrices=False)
 def power(j,l):
  g=stats[n,l,j]
  return g[:-1,:-1]/g[-1,-1]
 for basis in ('channel','mode'):
  b=torch.eye(a.size(1),dtype=a.dtype) if basis=='channel' else v
  def diag(j,l):
   return (b@power(j,l)@b.T).diag()
  r=torch.stack([diag(j,0)/diag(j,1).clamp_min(1e-10) for j in range(2)])
  p=int(r.min(0).values.argmax())
  impact=(a@b[p]).square().sum()
  print(n,basis,p,'pad ratios',*[round(float(x),2) for x in r[:,p]],'RMS % pad,in,edge',*[round(float((impact*diag(1,l)[p]/(a@power(1,l)@a.T).trace()).sqrt()*100),2) for l in range(3)])
