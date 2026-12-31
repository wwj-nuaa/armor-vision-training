from model3b import *
import onnx,json
class Deployment(nn.Module):
    def __init__(self,model,half):
        super().__init__()
        self.net=model
        self.fp16=half
        self.register_buffer('mean',torch.tensor([.485,.456,.406]))
        self.register_buffer('std',torch.tensor([.229,.224,.225]))
    def forward(self,x):
        # NHWC RGB uint8 avoids transferring four-byte normalized pixels.
        t=((x.float()/255-self.mean)/self.std).permute(0,3,1,2)
        p=self.net(t.half() if self.fp16 else t).float()
        h=p[:,0:1]
        peaks=torch.where(h==F.max_pool2d(h,3,1,1),h,torch.full_like(h,-100.))
        scores,indices=peaks.flatten().topk(64)
        rows=p[0].flatten(1).transpose(0,1).index_select(0,indices)
        return torch.cat((indices.float()[:,None],scores[:,None],rows[:,1:]),1)
if __name__=='__main__':
    torch.set_num_threads(6)
    ck=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
    a,j,e,b,k,g=ck['val']
    w,h=(1280,544) if k-.025*g>j-.025*e+.01 else (960,416)
    config=dict(width=w,height=h,epoch=ck['epoch'],stage=ck['stage'],validation=ck['val'])
    print(config,flush=True)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    for half in (False,True):
        net=ArmorV3B()
        net.load_state_dict(ck['model'])
        dev='cuda' if half else 'cpu'
        if half:net.half()
        m=Deployment(net,half).to(dev).eval()
        x=torch.randint(0,256,(1,h,w,3),dtype=torch.uint8,device=dev)
        path=out/('armor3b_fp16.onnx' if half else 'armor3b.onnx')
        torch.onnx.export(m,x,path,input_names=['rgb'],output_names=['peaks'],opset_version=17,dynamo=False)
        onnx.checker.check_model(str(path))
        print(path,path.stat().st_size,flush=True)
