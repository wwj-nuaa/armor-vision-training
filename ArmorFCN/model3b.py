from pathlib import Path
import torch,cv2,numpy as np,random,time,math
from torch import nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_small
root=Path(__file__).resolve().parent
out=root/'v3b'
base=root.parent/'dual'
data=base/'v1'
def block(a,b,k=3,s=1,g=1):
    return nn.Sequential(nn.Conv2d(a,b,k,s,k//2,groups=g,bias=False),nn.BatchNorm2d(b),nn.SiLU())
def sep(a,b):
    return nn.Sequential(block(a,a,3,1,a),block(a,b,1))
class ArmorV3B(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=mobilenet_v3_small().features
        self.proj=nn.ModuleList(nn.Conv2d(c,32,1) for c in [16,24,48,576])
        self.head=nn.Sequential(nn.Conv2d(32,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.SiLU(),nn.Conv2d(32,13,1))
        self.texture=nn.Sequential(block(1,12,3,2),block(12,20,3,2),block(20,24),sep(24,24))
        self.lateral=nn.ModuleList(block(c,8,1) for c in [16,24,48])
        self.digit=nn.Sequential(block(48,32,1),sep(32,32),block(32,32),sep(32,32),nn.Conv2d(32,4,1))
    def forward(self,x):
        # Max-channel intensity shares the same digit stroke representation for both colors.
        detail=self.texture(x.amax(1,keepdim=True))
        features=[]
        for i,layer in enumerate(self.encoder):
            x=layer(x)
            if i in (1,3,8,12):features.append(x)
        maps=[layer(t) for layer,t in zip(self.proj,features)]
        z=maps.pop()
        for skip in reversed(maps):
            z=skip+F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        parts=[detail]
        for j,layer in enumerate(self.lateral):
            t=layer(features[j])
            parts.append(t if j==0 else F.interpolate(t,scale_factor=2**j,mode='nearest'))
        return torch.cat([self.head(z),self.digit(torch.cat(parts,1))],1)
def load_samples(split):
    samples=[]
    for p in sorted((data/'images'/split).glob('*.jpg')):
        img=cv2.imdecode(np.fromfile(p,np.uint8),1)
        orig=(base/'labels'/split/(p.stem+'.txt')).read_text().splitlines()
        labels=[]
        for line in (data/'labels'/split/(p.stem+'.txt')).read_text().splitlines():
            assert orig.count(line)==1
            crop,=(base/'digits'/split).glob(f'*/{p.stem}_{orig.index(line)}.jpg')
            v=np.fromstring(line,sep=' ')
            q=v[5:].reshape(4,2)*[img.shape[1],img.shape[0]]
            labels.append((q,int(v[0]),'1347'.index(crop.parent.name)))
        samples.append((img,labels))
    return samples
def norm(x):
    return ((x.float()/255-x.new_tensor([.485,.456,.406],dtype=torch.float32))/x.new_tensor([.229,.224,.225],dtype=torch.float32)).permute(0,3,1,2)
if __name__=='__main__':
    torch.manual_seed(123)
    random.seed(123)
    cv2.setNumThreads(2)
    torch.set_num_threads(6)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.allow_tf32=True
    m=ArmorV3B()
    missing,extra=m.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True)['model'],strict=False)
    assert not extra and all(k.startswith(('texture','lateral','digit')) for k in missing)
    m.to(device,memory_format=torch.channels_last)
    print(device,sum(p.numel() for p in m.parameters()),flush=True)
    train=load_samples('train')
    val=load_samples('val')
    pool=[[] for _ in range(4)]
    for a,labels in train:
        for q,c,d in labels:pool[d].append((a,q,d))
    print(len(train),list(map(len,pool)),len(val),flush=True)
    def patch():
        a,q,d=random.choice(random.choice(pool))
        center=q.mean(0)
        scale=random.uniform(.52,.89)
        mat=cv2.getRotationMatrix2D(tuple(center),random.uniform(-9,9),scale)
        mat[0,:2]*=random.uniform(.8,1.15)
        pos=np.array([random.uniform(63,97),random.uniform(63,97)])
        mat[:,2]=pos-mat[:,:2]@center
        tile=cv2.warpAffine(a,mat,(160,160),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        if random.random()<.5:tile=tile[:,:,::-1]
        if random.random()<.22:tile=cv2.GaussianBlur(tile,(3,3),.65)
        return tile,int(pos[0]/4),int(pos[1]/4),d
    def batchimg(x):
        return norm(torch.as_tensor(np.stack(x)[:,:,:,::-1].copy(),device=device))
    def getloss(p,b,x,y,d):
        vals=p[b,13:,y,x]
        loss=F.cross_entropy(vals,d,label_smoothing=.025)
        for dx,dy in [(0,1),(1,0),(-1,0),(0,-1)]:
            loss=loss+.09*F.cross_entropy(p[b,13:,y+dy,x+dx],d,label_smoothing=.025)
        return loss
    def packed(samples,w,h):
        imgs=[]; targets=[]
        for i,(a,labels) in enumerate(samples):
            imgs.append(cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA))
            for q,c,d in labels:
                corners=q/[a.shape[1],a.shape[0]]*[w/4,h/4]
                center=corners.mean(0)
                targets.append([i,*np.floor(center),d,c,*(center-np.floor(center)),*((corners-center)/4).flatten()])
        return batchimg(imgs),torch.tensor(np.array(targets),device=device,dtype=torch.float32)
    @torch.inference_mode()
    def validate():
        m.eval()
        results=[]
        for w,h in [(960,416),(1280,544)]:
            correct=total=joint=0
            ce=0
            for start in range(0,len(val),4):
                x,t=packed(val[start:start+4],w,h)
                p=m(x)
                b,u,v,d,c=t[:,:5].long().T
                logits=p[b,13:,v,u]
                total+=len(d)
                correct+=(logits.argmax(1)==d).sum().item()
                ce+=F.cross_entropy(logits,d,reduction='sum').item()
                heat=p[:,0]
                peaks=heat.masked_fill(heat<F.max_pool2d(heat,3,1,1),-100)
                score,idx=F.max_pool2d(peaks,5,1,2,return_indices=True)
                j=idx[b,v,u]
                cand=p[b,:,j//p.shape[3],j%p.shape[3]]
                joint+=((score[b,v,u]>-.8473)&(cand[:,11:13].argmax(1)==c)&(cand[:,13:].argmax(1)==d)).sum().item()
            results.extend([correct/total,joint/total,ce/total])
        return results
    for net in [m.encoder,m.proj,m.head]:net.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.002,weight_decay=.002)
    best=-1
    def record(stage,ep,loss):
        global best
        r=validate()
        score=(r[1]+r[4])*.5-.025*(r[2]+r[5])
        print(stage,ep,'loss',round(loss,4),'val',np.round(r,4),'sec',round(time.time()-start,1),flush=True)
        with (out/'train.csv').open('a') as f:print(stage,ep,loss,*r,score,sep=',',file=f)
        ck=dict(model=m.state_dict(),stage=stage,epoch=ep,val=r)
        torch.save(ck,out/'last.pt')
        if score>best:
            best=score
            torch.save(ck,out/'best.pt')
    with (out/'train.csv').open('x') as f:print('stage,epoch,loss,acc960,joint960,ce960,acc1280,joint1280,ce1280,score',file=f)
    for ep in range(1,31):
        start=time.time()
        m.train()
        m.encoder.eval();m.head.eval()
        for g in opt.param_groups:g['lr']=.00015+.00185*(1+math.cos(math.pi*(ep-1)/30))/2
        losses=[]
        for _ in range(30):
            imgs,u,v,d=zip(*(patch() for j in range(32)))
            x=batchimg(imgs)
            x=x*(.81+.38*torch.rand(32,1,1,1,device=device))+.08*torch.randn_like(x)
            u,v,d=[torch.tensor(k,device=device) for k in [u,v,d]]
            p=m(x)
            loss=getloss(p,torch.arange(32,device=device),u,v,d)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        record('branch',ep,torch.stack(losses).mean().item())
    m.load_state_dict(torch.load(out/'best.pt',map_location=device,weights_only=True)['model'])
    m.requires_grad_(True)
    groups=[{'params':net.parameters(),'lr':lr} for net,lr in [(m.encoder,8e-6),(m.proj,1e-5),(m.head,1e-5),(m.texture,.00008),(m.lateral,.00008),(m.digit,.00008)]]
    opt=torch.optim.AdamW(groups,weight_decay=.001)
    for ep in range(1,7):
        start=time.time()
        random.shuffle(train)
        m.eval() # retain BN running statistics during small-batch joint tuning
        losses=[]
        for ix in range(0,len(train),4):
            x,t=packed(train[ix:ix+4],960,416)
            b,u,v,d,c=t[:,:5].long().T
            p=m(x)
            l=p[:,0]
            yy=torch.arange(l.shape[1],device=device)[None,:,None]
            xx=torch.arange(l.shape[2],device=device)[None,None,:]
            target=torch.zeros_like(l)
            heat=torch.exp(-.5*((xx-u[:,None,None])**2+(yy-v[:,None,None])**2))
            target.scatter_reduce_(0,b[:,None,None].expand_as(heat),heat,'amax')
            s=l.sigmoid()
            focal=torch.where(target==1,F.softplus(-l)*(1-s)**2,F.softplus(l)*s**2*(1-target)**4).sum()/len(b)
            pos=p[b,:,v,u]
            loss=focal+4*F.smooth_l1_loss(pos[:,1:11],t[:,5:],beta=.1)+.5*F.cross_entropy(pos[:,11:13],c)+getloss(p,b,u,v,d)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(),5)
            opt.step()
            losses.append(loss.detach())
        record('joint',ep,torch.stack(losses).mean().item())
