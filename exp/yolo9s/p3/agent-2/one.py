import subprocess as sp,json,numpy as np,glob,sys,pathlib
root=pathlib.Path(__file__).parent
def status():
 return json.loads(sp.check_output(['taladro','status']))
def note(line):
 print(line,flush=True)
 with open(root/'notes.md','a') as f: print(line,file=f)
paths=[line.split()[1:] for line in open(root/'single.log') if line.startswith('slice')]
for arg in sys.argv[1:]:
 s=status()
 if s['minutes_left']<3:break
 i=int(arg.split(',')[0])
 files=glob.glob(str(root/'single*.npy'))
 a=np.stack([np.load(f)[i] for f in files])
 low,good,box=a.sum(0)
 direction=np.sign(good*.4-low+box*2)
 amount=direction*float(arg.split(',')[1])
 name,start,end=paths[i]
 num=s['attempts']+1
 slug=f'{num:04d}_single{i}'
 note(f'{slug} {name} slice {start}:{end} probe n={48*len(a)} low {low:.4f} good {good:.4f} IoU {box:.4f}; change {amount:+.3f}')
 p=root/'edits'/(slug+'.py')
 p.write_text(f'''"""Shift {name} inputs {start}:{end} by {amount:+.3f} to improve calib score separation."""
def edit(model, ctx):
    weight = model.get_submodule("{name}").weight
    weight[:, {start}:{end}].mul_({1+amount})

''')
 for opt in [['--smoke'],[]]:
  if status()['minutes_left']<3:sys.exit()
  sp.run(['taladro','eval',str(p),*opt],check=True)
 row=(root/'results.tsv').read_text().splitlines()[-1].split('\t')
 note(f'{slug} dev {row[4]}, delta {row[5]}, {row[6]}. '+('Transferred.' if row[6]=='keep' else 'No improvement.'))
