import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import time, random, cv2, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "dual"
DATA = BASE / "v1"
W,H = 960,416
torch.set_num_threads(8)
cv2.setNumThreads(1)

class ArmorFCN(nn.Module):
    def __init__(self):
        super().__init__()
        m = mobilenet_v3_small()
        m.load_state_dict(torch.load(BASE/"mobile.pth",map_location="cpu",weights_only=True))
        self.encoder = m.features
        self.proj = nn.ModuleList(nn.Conv2d(c,32,1) for c in [16,24,48,576])
        self.head = nn.Sequential(nn.Conv2d(32,32,3,padding=1,bias=False),nn.BatchNorm2d(32),
                                  nn.SiLU(),nn.Conv2d(32,13,1))
        self.head[-1].bias.data[0] = -3
    def forward(self,x):
        maps=[]
        for i,layer in enumerate(self.encoder):
            x=layer(x)
            if i in (1,3,8,12):
                maps.append(self.proj[len(maps)](x))
        z=maps.pop()
        for skip in reversed(maps):
            z=skip+F.interpolate(z,size=skip.shape[-2:],mode="bilinear",align_corners=False)
        return self.head(z)

def sample(path,train):
    a=cv2.imdecode(np.fromfile(path,np.uint8),1)
    a=cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    if train:
        a=np.clip(a.astype(np.float32)*random.uniform(.8,1.2)+random.uniform(-12,12),0,255)
    t=np.zeros((12,H//4,W//4),np.float32)
    for row in np.loadtxt(DATA/"labels"/path.parent.name/(path.stem+".txt"),ndmin=2):
        q=row[5:].reshape(4,2)*[W/4,H/4]
        c=q.mean(0)
        x,y=c.astype(int)
        yy,xx=np.ogrid[:H//4,:W//4]
        t[0]=np.maximum(t[0],np.exp(-((xx-x)**2+(yy-y)**2)/2))
        t[1:,y,x]=np.r_[c-[x,y],(q-c).flatten()/4,row[0]]
    return torch.from_numpy(a).float()/255,torch.from_numpy(t)

def objective(p,t):
    h=t[:,0]
    mask=h==1
    l=p[:,0]
    s=l.sigmoid()
    focal=torch.where(mask,F.softplus(-l)*(1-s)**2,F.softplus(l)*s**2*(1-h)**4).sum()/mask.sum().clamp_min(1)
    a=p.permute(0,2,3,1)[mask]
    b=t.permute(0,2,3,1)[mask]
    reg=F.smooth_l1_loss(a[:,1:11],b[:,1:11],beta=.1)
    return focal+4*reg+.5*F.cross_entropy(a[:,11:],b[:,11].long())

def run(split,epoch):
    train=split=="train"
    model.train(train)
    paths=sorted((DATA/"images"/split).glob("*.jpg"))
    if train: random.shuffle(paths)
    total=0
    with torch.set_grad_enabled(train):
        for i in range(0,len(paths),4):
            x,t=map(torch.stack,zip(*(sample(p,train) for p in paths[i:i+4])))
            x=(x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
            loss=objective(model(x.permute(0,3,1,2)),t)
            if not torch.isfinite(loss): raise ValueError(loss)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),10)
                opt.step()
                if i%40==0: print(epoch,split,i+len(x),len(paths),round(loss.item(),4),flush=True)
            total+=loss.item()*len(x)
    return total/len(paths)

if __name__=="__main__":
    torch.manual_seed(42)
    random.seed(42)
    model=ArmorFCN().to("cpu",memory_format=torch.channels_last)
    print("device",next(model.parameters()).device,"threads",torch.get_num_threads(),"epochs 100 patience 20",flush=True)
    opt=torch.optim.AdamW([dict(params=model.encoder.parameters(),lr=.0002),
                           dict(params=list(model.proj.parameters())+list(model.head.parameters()),lr=.001)],weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,100)
    best=float("inf")
    with (ROOT/"metrics.csv").open("x") as f:
        print("epoch,train_loss,val_loss,seconds",file=f,flush=True)
        for epoch in range(1,101):
            start=time.time()
            tr=run("train",epoch)
            val=run("val",epoch)
            sched.step()
            for name in (["last","best"] if val<best else ["last"]):
                temp=ROOT/(name+".tmp")
                torch.save(dict(model=model.state_dict(),epoch=epoch,val_loss=val,optimizer=opt.state_dict()),temp)
                temp.replace(ROOT/(name+".pt"))
            if val<best: best,at=val,epoch
            print(epoch,tr,val,round(time.time()-start,1),sep=",",file=f,flush=True)
            print("epoch",epoch,"train",tr,"val",val,"best",at,flush=True)
            if epoch-at>=20: break
