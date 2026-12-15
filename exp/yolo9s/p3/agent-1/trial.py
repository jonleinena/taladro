import subprocess as sp,json,pathlib,csv,sys
root=pathlib.Path('exp/yolo9s/p3/agent-1')
for line in sys.stdin:
 n,name,desc,expr=line.strip().split('|')
 status=json.loads(sp.check_output(['taladro','status']))
 if status['minutes_left']<3:break
 path=root/'edits'/f'{n}_{name}.py'
 path.write_text(f'''"""{desc}"""
import torch

def edit(model, ctx):
    for i, tower in enumerate(model.head.anchor_convs):
        layer = tower[2]
        bins = torch.arange(16, device=layer.bias.device)
        for param in (layer.bias, layer.weight):
            z = param.view(4,16,-1)
            b = bins[:,None]
            bias = param is layer.bias
            z.add_({expr})
''')
 cmd=['taladro','eval',str(path)]
 if sp.call(cmd+['--smoke']) or sp.call(cmd):break
 row=list(csv.DictReader(open(root/'results.tsv'),delimiter='\t'))[-1]
 with open(root/'notes.md','a') as out:print(n,desc,expr,row['dev_map'],row['delta'],row['status'],file=out)
