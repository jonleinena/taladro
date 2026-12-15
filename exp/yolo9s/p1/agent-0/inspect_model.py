import torch,json,numpy as np
from libreyolo import LibreYOLO
m=LibreYOLO('/work/weights/LibreYOLO9s.pt',size='s',device='cpu').model.eval()
d=json.load(open('/data/coco/splits/calib.json'))
cats={x['id']:i for i,x in enumerate(d['categories'])}
s={x['id']:640/max(x['width'],x['height']) for x in d['images']}
n=np.zeros((3,80))
for a in d['annotations']:
 if not a['iscrowd']:n[np.searchsorted([72,165],max(a['bbox'][2:])*s[a['image_id']]),cats[a['category_id']]]+=1
b=np.array([t[2].bias.detach().numpy() for t in m.head.class_convs])
print(len(s),n.sum(1),b.mean(1),b.std(1))
for i,t in enumerate(m.head.class_convs):
 w=t[2].weight.detach().flatten(1)
 print(w.norm(dim=1).mean(),w.norm(dim=1).std(),np.corrcoef(b[i],np.log(n[i]+1))[0,1])
print(m.head.class_convs[0])
r=np.log(n+10)-b
r-=r.mean(1,keepdims=True)
r-=r.mean(0)
open('edits/0001_prior.py','w').write('"""Correct 12% of centered class-scale log frequency residual from calib."""\n\ndef edit(model, ctx):\n    shifts = '+repr((.12*r).round(5).tolist())+'\n    for tower, shift in zip(model.head.class_convs, shifts):\n        b = tower[2].bias\n        b.add_(b.new_tensor(shift))\n')
