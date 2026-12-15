import os,sys,subprocess,json,pathlib
D=pathlib.Path(__file__).parent
os.chdir(D.parents[3])
D=D.relative_to(pathlib.Path.cwd())
def status():
 return json.loads(subprocess.check_output(['taladro','status']))
def note(s):
 with (D/'notes.md').open('a') as f: print(s,file=f)
for spec in sys.argv[1:]:
 st=status()
 if st['minutes_left']<3 or st['run_spent_usd']>=st['run_usd_cap']:break
 i,k,h,center=spec.split(',')
 name=f"{st['attempts']+1:04}_component"
 path=D/'edits'/(name+'.py')
 path.write_text(f'''"""P{3+int(i)} common score correction from class mode {int(k)+1}, coefficient {h} centered at {center}"""
import torch
def edit(model,ctx):
    layer=model.head.class_convs[{i}][2]
    w,b=layer.weight.flatten(1),layer.bias
    u=torch.linalg.svd(w.cpu(),full_matrices=False)[0][:,{k}].to(w)
    u=u*u[0].sign()*{(-1 if i=="0" and k=="3" else 1)}
    w.add_((u@w)*{h})
    b.add_((u@b-({center}))*{h})
''')
 subprocess.run(['bash',D/'run.sh',name],check=True)
 if status()['attempts']<=st['attempts']:break
