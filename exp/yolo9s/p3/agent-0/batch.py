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
 name,level,a,b,h=spec.split(',')
 i=int(level)
 a,b,h=[float(x)/1000 for x in (a,b,h)]
 name=f"{st['attempts']+1:04}_{name}"
 path=D/'edits'/(name+'.py')
 path.write_text(f'''"""P{i+3} {name[5:]} calibration: logit slope delta {a}, offset {b}, mean residual coefficient {h}"""
def edit(model,ctx):
    layer=model.head.class_convs[{i}][2]
    w,b=layer.weight,layer.bias
    w.add_(w*{a}+w.mean(0)*{h})
    b.add_(b*{a}+({17+i}+b.mean())*{h}+{b})
''')
 subprocess.run(['bash',D/'run.sh',name],check=True)
 if status()['attempts']<=st['attempts']:break
