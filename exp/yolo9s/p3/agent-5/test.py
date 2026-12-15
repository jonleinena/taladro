import json,subprocess as sp,sys,pathlib
d=pathlib.Path(__file__).parent
for line in sys.argv[1:]:
 s=json.loads(sp.check_output(['taladro','status']))
 if s['minutes_left']<3:break
 if s['run_spent_usd']+.05>s['run_usd_cap']:break
 slug,layer,amt,pairs=line.split()
 f=d/'edits'/('%04d_'%(s['attempts']+1)+slug+'.py')
 desc=f'Scale low variance inputs of {layer} by {1-float(amt):g} preserving mean ({slug})'
 f.write_text(f'''"""{desc}"""
def edit(model, ctx):
    layer = model.backbone.{layer}
    for i, mean in {pairs}:
        w = layer.conv.weight[:, i]
        layer.bn.running_mean.sub_(({amt}) * mean * w.sum((1,2)))
        w.mul_(1 - ({amt}))
''')
 def out(*args):return sp.check_output(args,text=True)
 drift=out('python',d/'check.py',f).strip()
 print(desc,drift,flush=True)
 out('taladro','eval',f,'--smoke')
 a=json.loads(out('taladro','eval',f))
 note=f"{f.stem} {desc} {pairs} heldout {drift} dev {a['mAP']:.8f} {a['status']} delta {a['delta']:+.7f}"
 print(note,flush=True)
 with open(d/'notes.md','a') as h:print(note,file=h)
