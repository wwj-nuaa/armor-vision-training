from train31 import root,base,data,torch,nn,F,np,cv2,random,time,math,mobilenet_v3_small,conv
from texture32 import plane
out=root/'v32'
class Stroke(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(conv(2,16,1),conv(16,20,2),conv(20,24,1),conv(24,32,2),conv(32,40,1),conv(40,48,2),
                                  nn.Flatten(),nn.Dropout(.24),nn.Linear(1200,4))
    def forward(self,x):
        x=x.float()
        x=x-x.mean((2,3),keepdim=True)
        x=x/torch.sqrt(x.square().mean((2,3),keepdim=True)+25)
        detail=x-F.avg_pool2d(x,5,1,2)
        return self.layers(torch.cat([x,detail],1).to(self.layers[0][0].weight.dtype))
def dataset(split):
    records=[]
    for p in sorted((data/'digits'/split).glob('*/*.jpg')):
        a=cv2.imdecode(np.fromfile(p,np.uint8),1)
        records.append((cv2.resize(plane(a),(40,40),interpolation=cv2.INTER_AREA),cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),'1347'.index(p.parent.name),0.,int(p.name[:2])<10,1.))
    for p in sorted(out.glob(split+'_*.npz')):
        a=np.load(p)
        records.extend((x,t,int(a['digit']),float(h),True,float(r)) for x,t,h,r in zip(a['x'],a['teacher'],a['hard'],a['aspect']))
    return [torch.as_tensor(np.asarray(k),device=dev) for k in zip(*records)]
def augment(y):
    n=len(y)
    r=lambda:torch.rand(n,1,1,1,device=dev)
    # Perturb all four corners and apply a projective denominator after rectification.
    delta=torch.randn(n,2,2,2,device=dev)*(.045+.14*r())
    field=F.interpolate(delta,(40,40),mode='bilinear',align_corners=True).permute(0,2,3,1)
    g=coords+field
    g=g/(1+g[:,:,:,0:1]*(r()-.5)*.23)
    y=F.grid_sample(y,g,padding_mode='border',align_corners=False)
    # Thin side faces have few horizontal samples after camera projection.
    for w,prob in [(13,.15),(21,.22)]:
        narrow=F.interpolate(y,(34,w),mode='bilinear',align_corners=False,antialias=True)
        y=torch.where(r()<prob,F.interpolate(narrow,(40,40),mode='bilinear',align_corners=False),y)
    y=torch.where(r()<.24,F.avg_pool2d(y,(3,5),1,(1,2)),y)
    y=torch.where(r()<.16,torch.roll(y,2,3)*.28+y*.72,y)
    return ((y/255).clamp(0,1)**(.62+.9*r())*255*(.42+1.2*r())+r()*23+torch.randn_like(y)*r()*8).clamp(0,255)
if __name__=='__main__':
    torch.set_num_threads(5)
    torch.manual_seed(3218)
    np.random.seed(3218)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    coords=F.affine_grid(torch.eye(2,3,device=dev)[None],(1,1,40,40),align_corners=False)
    assert len(list(out.glob('train_*.npz')))==12 and len(list(out.glob('val_*.npz')))==2
    x,t,d,h,far,aspect=dataset('train')
    vx,vt,vd,vh,vfar,va=dataset('val')
    print(dev,len(x),len(vx),torch.bincount(d),far.sum(),int((aspect<.65).sum()),flush=True)
    teacher=mobilenet_v3_small(num_classes=4)
    teacher.load_state_dict(torch.load(base/'digits_best.pth',map_location='cpu',weights_only=True))
    teacher.eval().to(dev)
    with torch.no_grad():
        def teach(b):
            b=b[:,None].float()/255
            return teacher((b-torch.tensor([.485,.456,.406],device=dev)[None,:,None,None])/torch.tensor([.229,.224,.225],device=dev)[None,:,None,None])
        z=torch.cat([teach(b) for b in t.split(64)])
        prob=z.softmax(1).gather(1,d[:,None]).flatten()
    weights=1+.3*far.float()+1.35*h.float()+1.6*(aspect<.65).float()+.3*(1-prob)
    for j in range(4):weights[d==j]/=weights[d==j].sum()
    m=Stroke().to(dev,memory_format=torch.channels_last)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.003)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,50,eta_min=.00004)
    # Validation stress bank: independent fixed perturbations of all classes, including 4.
    stress=torch.cat([augment(vx[:,None].float()) for _ in range(3)])
    target=vd.repeat(3)
    best=-1
    with (out/'train.csv').open('x') as f:
        print('epoch,loss,acc,far_acc,side_acc,stress_4,score',file=f,flush=True)
        for ep in range(1,51):
            m.train()
            losses=[]
            for ids in torch.multinomial(weights,64*60,True).view(-1,64):
                y=augment(x[ids,None].float())
                pred=m(y)
                kd=F.kl_div(F.log_softmax(pred/2,dim=1),F.softmax(z[ids]/2,dim=1),reduction='none').sum(1)*4
                alpha=.18*prob[ids]
                loss=((1-alpha)*F.cross_entropy(pred,d[ids],label_smoothing=.015,reduction='none')+alpha*kd).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            sched.step()
            m.eval()
            with torch.no_grad():
                logits=m(vx[:,None])
                ok=(logits.argmax(1)==vd).float()
                acc=float(ok.mean())
                facc=float(ok[vfar].mean())
                side=float(ok[va<.65].mean())
                p=torch.cat([m(b) for b in stress.split(128)])
                hit=(p.argmax(1)==target).float()
                four=float(hit[target==2].mean())
                score=.25*acc+.2*facc+.15*side+.2*four+.2*float(hit.mean())-.05*float(F.cross_entropy(p,target))
                print(ep,float(torch.stack(losses).mean()),acc,facc,side,four,score,sep=',',file=f,flush=True)
                if score>best:
                    best=score
                    torch.save(dict(epoch=ep,model=m.state_dict(),val=acc,far=facc),out/'stroke.pt')
                    print('best',ep,acc,facc,side,four,flush=True)
        print('finished',flush=True)
