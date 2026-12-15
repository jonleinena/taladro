import json,subprocess,pathlib,csv
def status():
 return json.loads(subprocess.check_output(['taladro','status']))
def trial(name,idea,body):
 s=status()
 if s['minutes_left']<3:quit()
 slug=f"{s['attempts']+1:04}_{name}"
 with open('notes.md','a') as f:print(slug,idea,file=f)
 path=pathlib.Path('edits',slug+'.py')
 path.write_text(f'"""{idea}"""\n\ndef edit(model, ctx):\n    import torch\n    for i, tower in enumerate(model.head.class_convs):\n        w = tower[2].weight.flatten(1)\n        b = tower[2].bias\n        '+body.replace('\n','\n        ')+'\n')
 subprocess.run(['bash','run.sh',slug],check=True)
 r=list(csv.DictReader(open('results.tsv'),delimiter='\t'))[-1]
 assert slug in r['edit']
 kept=r['status']=='keep'
 with open('notes.md','a') as f:print(r['dev_map'],r['delta'],r['status'],'Supports this direction locally.' if kept else 'No gain at this strength on current parent.',file=f)
 return kept
def pair(name,idea,body,x):
 k=trial(name,idea+f' ({x})',body.replace('FACTOR',str(x)))
 return trial(name,idea+(' extend' if k else ' reverse') ,body.replace('FACTOR',str(x*.65 if k else -x)))
if __name__=='__main__':
 pair('temperature','Sharpen P5 relative to P3 around logit .2 based on calib IoU coverage','a = FACTOR * (i-1)\nw.mul_(1+a)\nb.sub_(.2).mul_(1+a).add_(.2)',.09)
 pair('scale','Favor finer levels for stronger midrange precision','b.add_(FACTOR*(1-i))',.12)
 pair('common','Reduce shared row contribution to favor class specificity','w.sub_(FACTOR*w.mean(0))',.035)
 pair('contrast','Separate highly aligned class rows by cosine weighted differences','u = torch.nn.functional.normalize(w)\na = (u @ u.T - .6).clamp_min(0)\nw.add_(FACTOR*(a.sum(1,keepdim=True)*w-a@w))',.12)
 pair('norm','Shrink class row norm variation across levels around logit zero','n=w.norm(dim=1)\na=1+FACTOR*(n.mean()/n-1)\nw.mul_(a[:,None])\nb.mul_(a)',.45)
