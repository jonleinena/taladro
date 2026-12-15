import torch,sys,cv2,json,random,mmap,collections
from libreyolo import LibreYOLO
from torchvision.ops import box_iou
torch.set_grad_enabled(False)
torch.set_num_threads(2)
cv2.setNumThreads(1)
m=LibreYOLO(sys.argv[1],size='s',device='cpu').model.eval()
f=open('/data/coco/splits/calib.json','rb')
a=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
def rows(key):
    i=a.find(b'[',a.find(key))+1
    while a[i:i+1]!=b']':
        j=a.find(b'}',i)+1
        if a[i:j].count(b"{")>1:j=a.find(b"}",j)+1
        yield json.loads(a[i:j])
        i=j
        while a[i:i+1] in (b',',b' '):i+=1
ims=list(rows(b'"images":'))
random.Random(33).shuffle(ims)
ims=ims[:int(sys.argv[2])]
gt={i['id']:[] for i in ims}
for r in rows(b'"annotations":'):
    if r['image_id'] in gt and not r['iscrowd']:
        x,y,w,h=r['bbox']
        gt[r['image_id']].append([x,y,x+w,y+h])
data={}
def hook(k):
    def get(l,x,y):data[k]=(x[0],y)
    return get
modes=[]
for i,t in enumerate(m.head.anchor_convs):
    t[2].register_forward_hook(hook(i))
    m.head.class_convs[i][2].register_forward_hook(hook(i+3))
    w=t[2].weight.reshape(4,16,16)
    u,s,v=torch.linalg.svd(w-w.mean(1,True))
    modes.append(torch.einsum('dbk,dk,dkc->kdbc',u,s,v)[:15])
bins=torch.arange(16.)
sign=torch.tensor([-1,-1,1,1])
acc=torch.zeros(3,2,15,4,dtype=torch.double)
cnt=torch.zeros(3,2)
for j,r in enumerate(ims):
    if j and j%500==0:
        print(j,cnt.tolist(),flush=True)
        torch.save((acc,cnt),sys.argv[3])
    if not gt[r['id']]:continue
    im=cv2.imread('/data/coco/train2017/'+r['file_name'])
    h,w=im.shape[:2]
    z=640/max(h,w)
    im=cv2.resize(im,(round(z*w),round(z*h)))
    h,w=im.shape[:2]
    x,y=(640-w)//2,(640-h)//2
    inp=torch.full((640,640,3),114,dtype=torch.uint8)
    inp[y:y+h,x:x+w]=torch.from_numpy(im).flip(-1)
    boxes=torch.tensor(gt[r['id']])*z+torch.tensor([x,y,x,y])
    m(inp.permute(2,0,1).unsqueeze(0).float()/255)
    for i in range(3):
        stride=8<<i
        score=data[i+3][1][0].amax(0).sigmoid()
        yy,xx=torch.where(score>.25)
        if not len(xx):continue
        p=data[i][1][0,:,yy,xx].T.reshape(-1,4,16).softmax(-1)
        dist=p@bins
        pred=(torch.stack([xx,yy,xx,yy],1)+.5+sign*dist)*stride
        iou,idx=box_iou(pred,boxes).max(1)
        keep=iou>.55
        if not keep.any():continue
        feat=data[i][0][0,:,yy,xx].T.reshape(-1,4,16)
        delta=torch.einsum('kdbc,ndc,ndb->knd',modes[i],feat,p*(bins-dist[:,:,None]))
        target=(boxes[idx]-pred)*sign/stride
        weight=score[yy,xx]*keep
        acc[i,j%2]+=(delta*target.clamp(-.1,.1)*weight[:,None]).sum(1)
        cnt[i,j%2]+=weight.sum()
torch.save((acc,cnt),sys.argv[3])
