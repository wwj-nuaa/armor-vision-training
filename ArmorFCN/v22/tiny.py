import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model3b import root,base,data,torch,nn,F,np,cv2,random,time,math,mobilenet_v3_small
out=root/'v22'
def conv(a,b,s):
    return nn.Sequential(nn.Conv2d(a,b,3,s,1,bias=False),nn.BatchNorm2d(b),nn.ReLU())
class TinyDigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.Sequential(conv(1,16,2),conv(16,24,2),conv(24,24,1),conv(24,32,2),conv(32,48,1),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(48,4))
    def forward(self,x):
        return self.layers((x.float()-100)/60)
def dataset(split):
    records=[]
    for p in sorted((data/'digits'/split).glob('*/*.jpg')):
        a=cv2.imdecode(np.fromfile(p,np.uint8),0)
        records.append((cv2.resize(a,(48,48),interpolation=cv2.INTER_AREA),a,'1347'.index(p.parent.name),0.,int(p.name[:2])<10))
    for p in sorted((root/"v31").glob(split+'_*.npz')):
        a=np.load(p)
        records.extend((cv2.resize(t,(48,48),interpolation=cv2.INTER_AREA),t,int(a['digit']),float(h),True) for x,t,h in zip(a['x'],a['teacher'],a['hard']))
    return [torch.as_tensor(np.asarray(k),device=dev) for k in zip(*records)]
if __name__=='__main__':
    torch.set_num_threads(5)
    torch.manual_seed(318)
    np.random.seed(318)
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    assert len(list((root/"v31").glob('train_*.npz')))==6 and len(list((root/"v31").glob('val_*.npz')))==2
    x,t,d,h,far=dataset('train')
    vx,vt,vd,vh,vfar=dataset('val')
    print(dev,len(x),len(vx),torch.bincount(d),far.sum(),flush=True)
    teacher=mobilenet_v3_small(num_classes=4)
    teacher.load_state_dict(torch.load(base/'digits_best.pth',map_location='cpu',weights_only=True))
    teacher.eval().to(dev)
    with torch.no_grad():
        def teach(b):
            b=b[:,None].float()/255
            return teacher((b-torch.tensor([.485,.456,.406],device=dev)[None,:,None,None])/torch.tensor([.229,.224,.225],device=dev)[None,:,None,None])
        z=torch.cat([teach(b) for b in t.split(64)])
        prob=z.softmax(1).gather(1,d[:,None]).flatten()
        print('teacher',float((z.argmax(1)==d).float().mean()),'hard',int((h>.4).sum()),flush=True)
    # Per-class balancing, plus extra sampling for small targets and uncertain examples.
    weights=(1+.6*far.float()+2*h.float()+.6*(1-prob))
    for j in range(4):weights[d==j]/=weights[d==j].sum()
    m=TinyDigitNet().to(dev)
    opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,80,eta_min=.00006)
    best=-1
    with (out/'tiny.csv').open('x') as f:
        print('epoch,loss,acc,far_acc,far_ce,score',file=f)
        for ep in range(1,81):
            m.train()
            losses=[]
            for ids in torch.multinomial(weights,64*32,True).view(-1,64):
                y=x[ids,None].float()
                mat=torch.eye(2,3,device=dev)[None]+torch.randn(64,2,3,device=dev)*.068
                mat[:,:,2]*=1.4
                grid=F.affine_grid(mat,y.shape,align_corners=False)
                y=F.grid_sample(y,grid,padding_mode='border',align_corners=False)
                r=lambda:torch.rand(64,1,1,1,device=dev)
                y=torch.where(r()<.28,F.avg_pool2d(y,3,1,1),y)
                y=((y/255).clamp(0,1)**(.68+.76*r())*255*(.44+1.05*r())+r()*22+torch.randn_like(y)*r()*7).clamp(0,255)
                pred=m(y)
                # Trust ground truth when the teacher disagrees.
                kd=F.kl_div(F.log_softmax(pred/2,dim=1),F.softmax(z[ids]/2,dim=1),reduction='none').sum(1)*4
                alpha=.32*prob[ids]
                loss=((1-alpha)*F.cross_entropy(pred,d[ids],label_smoothing=.015,reduction='none')+alpha*kd).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.detach())
            sched.step()
            m.eval()
            with torch.no_grad():
                logits=m(vx[:,None])
                ok=logits.argmax(1)==vd
                acc=float(ok.float().mean())
                facc=float(ok[vfar].float().mean())
                fce=float(F.cross_entropy(logits[vfar],vd[vfar]))
                score=.5*(acc+facc)-.04*fce
                print(ep,float(torch.stack(losses).mean()),acc,facc,fce,score,sep=',',file=f,flush=True)
                if score>best:
                    best=score
                    torch.save(dict(epoch=ep,model=m.state_dict(),val=acc,far=facc),out/'tiny.pt')
                    print('best',ep,acc,facc,fce,flush=True)
        print('finished',flush=True)

    m.load_state_dict(torch.load(out/'tiny.pt',map_location='cpu',weights_only=False)['model'])
    torch.onnx.export(m.cpu().eval(),torch.zeros(1,1,48,48),str(out/'tiny.onnx'),input_names=['x'],output_names=['y'],dynamic_axes={'x':{0:'n'},'y':{0:'n'}},opset_version=17,dynamo=False)
