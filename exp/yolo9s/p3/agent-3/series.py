import subprocess as sp, json,csv,pathlib,time,sys
d=pathlib.Path(__file__).resolve().parent.relative_to(pathlib.Path.cwd())
def status():return json.loads(sp.check_output(['taladro','status']))
def record():
    r=list(csv.DictReader(open(d/'results.tsv'),delimiter='\t'))[-1]
    line=f"* {r['edit']} {r['idea']} {r['dev_map']} ({r['delta']}) "
    if line not in (d/'notes.md').read_text():
        print(line,flush=True)
        with open(d/'notes.md','a') as f: print(line+('Improved ranking or localization, keep.' if float(r['delta'])>0 else 'No gain on this parent, avoid increasing this step.'),file=f)
def trial(name,desc,body):
    st=status()
    if st['minutes_left']<3:sys.exit()
    i=st['attempts']+1
    p=d/'edits'/f'{i:04}_{name}.py'
    p.write_text(f'"""{desc}"""\nimport torch\ndef edit(model,ctx):\n'+''.join('    '+l+'\n' for l in body.splitlines()))
    for flags in [['--smoke'],[]]:
        a=sp.run(['taladro','eval',str(p)]+flags,stdout=sp.PIPE,text=True)
        if a.returncode:print(a.stdout);sys.exit(1)
    record()
def spectral(kind,layer,part,step,scale='012'):
    groups=4 if kind=='anchor' and layer else 1
    trial('spectrum',f'{kind} layer {layer} scales {scale} adjust {part} modes by {step:+.1%} to balance detail and shared signal.',f'''for i in {list(map(int,scale))}:
    layer=model.head.{kind}_convs[i][{layer}]
    for w in getattr(layer,"conv",layer).weight.flatten(1).chunk({groups}):
        u,s,v=torch.linalg.svd(w.double().cpu(),full_matrices=False)
        k={dict(last='slice(-1,None)',two='slice(-2,None)',tail='slice(4*len(s)//5,None)',top='slice(0,1)',middle='slice(1,len(s)//2)',half='slice(len(s)//2,None)')[part]}
        w.add_(((u[:,k]*s[k])@v[k]).to(w),alpha={step})''')
def pair(th,step,center=False):
    trial('pairs',f'Adjust class contrast {step:+.1%} for cosine above {th}, centered={center}, targeting confusion.',f'''for tower in model.head.class_convs:
    w=tower[2].weight.flatten(1)
    x=w-w.mean(0) if {center} else w
    u=torch.nn.functional.normalize(x)
    a=((u@u.T)>{th}).float().fill_diagonal_(0)
    n=a.sum(1,keepdim=True)
    w.add_((n*w-a@w)/n.clamp_min(1),alpha={step})''')
def centered(scale,k,step):
    trial('center',f'P{int(scale)+3} box centered SVD modes {k} by {step:+.1%}, excluding softmax null direction.',f'''for w in model.head.anchor_convs[{scale}][2].weight.flatten(1).chunk(4):
    x=w.double().cpu()
    u,s,v=torch.linalg.svd(x-x.mean(0),full_matrices=False)
    k=slice({k})
    w.add_(((u[:,k]*s[k])@v[k]).to(w),alpha={step})''')
