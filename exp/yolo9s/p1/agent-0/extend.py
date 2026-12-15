from loop import trial,pair
code='w.sub_(FACTOR*w.mean(0))'
for x in [.05,.05,.04,.03]:
 if not trial('common_more',f'Further attenuate shared class row by {x}',code.replace('FACTOR',str(x))):
    trial('common_refine',f'Try smaller shared attenuation {x/3:.4f}',code.replace('FACTOR',str(x/3)))
    break
pair('common_scale','Attenuate shared component more on coarse levels with larger BN spread','w.sub_(FACTOR*(i-1)*w.mean(0))',.018)
