import sys,random,time,math
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
import torch,numpy as np,cv2
from torch import nn
import torch.nn.functional as F
assert torch.cuda.is_available()
from train import ArmorFCN,ROOT,DATA,objective
torch.set_num_threads(3)
cv2.setNumThreads(3)
dev='cuda'
class Student(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder=ArmorFCN().encoder[:9]
        self.proj=nn.ModuleList(nn.Conv2d(c,n,1) for c in [16,24,48])
        self.head=nn.Sequential(nn.Conv2d(n,n,3,padding=1,bias=False),nn.BatchNorm2d(n),nn.SiLU(),nn.Conv2d(n,13,1))
        self.head[-1].bias.data[0]=-3
    def forward(self,x):
        maps=[]
        for i,l in enumerate(self.encoder):
            x=l(x)
            if i in (1,3,8):maps.append(self.proj[len(maps)](x))
        z=maps.pop()
        for skip in reversed(maps):z=skip+F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return self.head(z)
def pack(split,w,h):
    rows=[]
    for p in sorted((DATA/'images'/split).glob('*.jpg')):
        assert int(p.name[:2]) not in {4,7,12,14,20,22,31,35}
        a=cv2.imdecode(np.fromfile(p,np.uint8),1)
        rh=round(w*a.shape[0]/a.shape[1]);top=(h-rh)//2
        img=np.full((h,w,3),114,np.uint8)
        img[top:top+rh]=cv2.resize(a,(w,rh),interpolation=cv2.INTER_AREA)[:,:,::-1]
        t=np.zeros((12,h//4,w//4),np.float32)
        yy,xx=np.ogrid[:h//4,:w//4]
        for row in np.loadtxt(DATA/'labels'/split/(p.stem+'.txt'),ndmin=2):
            q=(row[5:].reshape(4,2)*[w,rh]+[0,top])/4
            c=q.mean(0);x,y=c.astype(int)
            t[0]=np.maximum(t[0],np.exp(-((xx-x)**2+(yy-y)**2)/2))
            t[1:,y,x]=np.r_[c-[x,y],(q-c).flatten()/4,row[0]]
        rows.append((img,t))
    return [torch.from_numpy(np.stack(r)) for r in zip(*rows)]
def fit(name,w,h,n):
    random.seed(121);torch.manual_seed(121)
    train,val=[pack(k,w,h) for k in ('train','val')]
    teacher=ArmorFCN()
    teacher.load_state_dict(torch.load(ROOT/'best.pt',map_location='cpu',weights_only=True)['model'])
    m=Student(n);m.encoder.load_state_dict(teacher.encoder[:9].state_dict())
    m.to(dev,memory_format=torch.channels_last)
    mean=torch.tensor([.485,.456,.406],device=dev);std=torch.tensor([.229,.224,.225],device=dev)
    def norm(x):return ((x/255-mean)/std).permute(0,3,1,2)
    teacher.eval().to(dev,memory_format=torch.channels_last)
    with torch.no_grad(),torch.autocast(dev,dtype=torch.bfloat16):
        soft=torch.cat([teacher(norm(x.to(dev)))[:,0].float().sigmoid().cpu() for x in train[0].split(8)])
    del teacher
    opt=torch.optim.AdamW([dict(params=m.encoder.parameters(),lr=.00022),dict(params=[*m.proj.parameters(),*m.head.parameters()],lr=.001)],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,150,eta_min=.00001)
    best=1e9;at=0
    def run(data,training):
        m.train(training);total=0
        order=torch.randperm(len(data[0])) if training else torch.arange(len(data[0]))
        for ids in order.split(12):
            a,t=[x.index_select(0,ids).to(dev,non_blocking=True) for x in data]
            if training:
                r=lambda:torch.rand(len(ids),1,1,1,device=dev)
                a=(a*(.73+.54*r())+r()*26-13).clamp(0,255)
                z=soft.index_select(0,ids).to(dev)
                dx,dy=random.randint(-3,3),random.randint(-15,15)
                a=torch.roll(a,(dy*4,dx*4),(1,2))
                t=torch.roll(t,(dy,dx),(2,3));z=torch.roll(z,(dy,dx),(1,2))
            with torch.autocast(dev,dtype=torch.bfloat16):
                p=m(norm(a)).float()
            loss=objective(p,t)
            if training:
                loss=loss+.25*((p[:,0].sigmoid()-z).square()*z).sum()/z.sum().clamp_min(1)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),10);opt.step()
            total+=loss.detach()*len(ids)
        return float(total/len(order))
    with (out/(name+'.csv')).open('w') as f:
        print('epoch,train,val,best,seconds',file=f)
        for ep in range(1,151):
            st=time.time()
            tr=run(train,True)
            with torch.no_grad():v=run(val,False)
            sched.step()
            if v<best:
                best=v;at=ep
                torch.save(dict(model=m.state_dict(),epoch=ep,val=v),out/(name+'.pt'))
            print(ep,tr,v,at,time.time()-st,sep=',',file=f,flush=True)
            print(name,ep,tr,v,at,time.time()-st,flush=True)
            if ep-at>=25:break
    m.load_state_dict(torch.load(out/(name+'.pt'),map_location='cpu',weights_only=True)['model'])
    torch.onnx.export(m.cpu().eval(),torch.zeros(1,3,h,w),str(out/(name+'.onnx')),input_names=['x'],output_names=['y'],opset_version=17,dynamo=False)
if __name__=='__main__':
    for cfg in [('S',640,480,24),('Lite',576,432,16)]:
        if not (out/(cfg[0]+'.onnx')).exists():fit(*cfg)
