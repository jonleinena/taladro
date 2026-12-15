import ast,numpy as np,sys
rows={}
for line in open(sys.argv[1]):
 if line.startswith('metrics'):
  _,n,i,data=line.split(' ',3)
  rows.setdefault(i,[]).append(ast.literal_eval(data))
for i,v in rows.items():
 x=np.array(v)-np.array(rows['-1'][:len(v)])
 print(i,x.mean(0).round(6),(x>0).sum(0),len(v))
