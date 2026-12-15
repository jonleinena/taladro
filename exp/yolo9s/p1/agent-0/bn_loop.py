from loop import trial,pair
body="""if i:
    continue
from PIL import Image
import numpy as np
from libreyolo.preprocess.yolo9 import preprocess_numpy
layers = [l for k,l in model.named_modules() if k.startswith('PREFIX') and isinstance(l,torch.nn.BatchNorm2d)]
stats = {l: [] for l in layers}
def collect(l, inputs):
    v,u = torch.var_mean(inputs[0].float(), (0,2,3), unbiased=False)
    stats[l].append(torch.stack([u,v+u.square()]))
hooks = [l.register_forward_pre_hook(collect) for l in layers]
paths = list(ctx.calib_image_paths(160, seed=42))
try:
    for j in range(0,len(paths),8):
        batch = [preprocess_numpy(np.asarray(Image.open(p).convert('RGB')))[0] for p in paths[j:j+8]]
        model(torch.as_tensor(np.stack(batch),device=b.device,dtype=w.dtype))
finally:
    for h in hooks:
        h.remove()
for l in layers:
    u,q = torch.stack(stats[l]).mean(0)
    v = (q-u.square()).clamp_min(0)
    if MEAN:
        l.running_mean.lerp_(u.to(l.running_mean), FACTOR)
    if VAR:
        l.running_var.lerp_(v.to(l.running_var), FACTOR)"""
for prefix,step in [('head.class_convs.',.18),('neck.',.04)]:
 for mean,var in [(True,True),(True,False),(False,True)]:
    part='moments' if mean and var else ('mean' if mean else 'variance')
    code=body.replace('PREFIX',prefix).replace('MEAN',str(mean)).replace('VAR',str(var))
    idea=f'Blend {prefix.strip(".")} BN {part} toward 160 calib images by {step}'
    if trial('bn_'+part,idea,code.replace('FACTOR',str(step))):
        trial('bn_'+part,'Extend '+idea,code.replace('FACTOR',str(step)))
    elif mean and var:
        trial('bn_reverse','Counteract excess activation spread by reversing '+idea,code.replace('FACTOR',str(-step)).replace('l.running_var.lerp_(v.to(l.running_var), -'+str(step)+')','l.running_var.lerp_(v.to(l.running_var).minimum(2*l.running_var), -'+str(step)+')'))
