exec(open('quality.py').read().split('rows=[]')[0])
stats={}
def collect(layer,inputs):
 x=inputs[0]
 v,u=torch.var_mean(x,(0,2,3),unbiased=False)
 stats.setdefault(layer,[]).append(torch.stack([u,v+u.square()]))
layers={k:v for k,v in m.named_modules() if isinstance(v,torch.nn.BatchNorm2d) and (k.startswith('neck.') or k.startswith('head.class_convs'))}
for l in layers.values():l.register_forward_pre_hook(collect)
with torch.no_grad():
 for id in list(gt)[:128]:
  x,r=preprocess_numpy(np.asarray(Image.open(f'/data/coco/train2017/{id:012}.jpg').convert('RGB')))
  m(torch.tensor(x)[None])
 for k,l in layers.items():
  u,q=torch.stack(stats[l]).mean(0)
  shift=(u-l.running_mean)/(l.running_var+l.eps).sqrt()
  scale=((q-u.square()+l.eps)/(l.running_var+l.eps)).sqrt()
  print(k,*[round(float(z),4) for z in [shift.square().mean().sqrt(),scale.median(),scale.std(),scale.min(),scale.max()]])
