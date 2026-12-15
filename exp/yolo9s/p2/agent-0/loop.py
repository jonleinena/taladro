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
def temp(name,idea,slopes,offsets=(0,0,0)):
 return trial(name,idea,f"""a = {slopes}[i]
w.mul_(1+a)
b.mul_(1+a).add_({offsets}[i])""")
