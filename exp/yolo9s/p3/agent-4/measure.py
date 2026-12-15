import torch,json,random,sys
from libreyolo import LibreYOLO
torch.set_num_threads(2)
m=LibreYOLO(sys.argv[1],size='s',device='cpu').model
images=json.load(open('/data/coco/splits/calib.json'))['images']
class C:
 def calib_image_paths(self,n,seed):
  return ['/data/coco/train2017/'+x['file_name'] for x in random.Random(seed).sample(images,64)]
exec(open('template.txt').read().split('        b.running_mean')[0]+'''
        s=b.running_var+b.eps
        print(next(k for k,l in model.named_modules() if l is b), *[round(float(x),4) for x in [((u-b.running_mean).square()/s).mean().sqrt(), ((q-u.square()+b.eps)/s).sqrt().median(), (((q-u.square()+b.eps)/s).sqrt()-1).square().mean().sqrt()]])
''')
with torch.no_grad():edit(m,C())
