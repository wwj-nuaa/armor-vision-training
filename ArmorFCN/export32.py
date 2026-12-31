from train32 import *
from model3b import ArmorV3B
import onnx,json
class Model32(nn.Module):
    def __init__(self,half=False):
        super().__init__()
        detector=ArmorV3B()
        detector.load_state_dict(torch.load(root/'v3b/best.pt',map_location='cpu',weights_only=True)['model'])
        self.encoder,self.proj,self.head=detector.encoder,detector.proj,detector.head
        self.stroke=Stroke()
        self.stroke.load_state_dict(torch.load(out/'stroke.pt',map_location='cpu',weights_only=True)['model'])
        if half:self.half()
        self.fp16=half
        self.register_buffer('mean',torch.tensor([.485,.456,.406]))
        self.register_buffer('std',torch.tensor([.229,.224,.225]))
        self.register_buffer('scale',torch.tensor([3240/240,1380/104]))
        v,u=torch.meshgrid(torch.linspace(0,1,40),torch.linspace(0,1,40),indexing='ij')
        self.register_buffer('grid',torch.stack([(1-u)*(1-v),u*(1-v),u*v,(1-u)*v],-1).reshape(1600,4))
    def forward(self,rgb,gray):
        x=((rgb.float()/255-self.mean)/self.std).permute(0,3,1,2)
        if self.fp16:x=x.half()
        maps=[]
        for i,layer in enumerate(self.encoder):
            x=layer(x)
            if i in (1,3,8,12):maps.append(self.proj[len(maps)](x))
        z=maps.pop()
        for skip in reversed(maps):
            z=skip+F.interpolate(z,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        p=self.head(z).float()
        h=p[:,:1]
        peaks=torch.where(h==F.max_pool2d(h,3,1,1),h,torch.full_like(h,-100.))
        scores,idx=peaks.flatten().topk(16)
        rows=p[0].flatten(1).transpose(0,1).index_select(0,idx)
        center=torch.stack((idx%240,idx//240),1).float()+rows[:,1:3]
        q=(center[:,None]+rows[:,3:11].reshape(16,4,2)*4)*self.scale
        xy=self.grid@q
        # Bilinear fetch of only 16x40x40 samples. No FP32 expansion of the full 4K ROI.
        xx=xy[:,:,0].clamp(0,3238.999)
        yy=xy[:,:,1].clamp(0,1378.999)
        left=xx.floor()
        top=yy.floor()
        fx=xx-left
        fy=yy-top
        offset=(top*3240+left).long()
        flat=gray.flatten()
        def take(delta):
            return flat.index_select(0,(offset+delta).flatten()).view(16,1600).float()
        tile=(take(0)*(1-fx)+take(1)*fx)*(1-fy)+(take(3240)*(1-fx)+take(3241)*fx)*fy
        logits=self.stroke(tile.reshape(16,1,40,40)).float()
        return torch.cat([idx.float()[:,None],scores[:,None],rows[:,1:],logits],1)
if __name__=='__main__':
    torch.set_num_threads(6)
    for half in (False,True):
        dev='cuda' if half else 'cpu'
        m=Model32(half).eval().to(dev)
        path=out/('armor32_fp16.onnx' if half else 'armor32.onnx')
        args=(torch.zeros((1,416,960,3),device=dev,dtype=torch.uint8),torch.zeros((1380,3240),device=dev,dtype=torch.uint8))
        torch.onnx.export(m,args,path,input_names=['rgb','gray'],output_names=['peaks'],opset_version=17,dynamo=False)
        onnx.checker.check_model(str(path))
        print(path,path.stat().st_size,sum(p.numel() for p in m.parameters()))
    (out/'config.json').write_text(json.dumps(dict(width=960,height=416,threads=8,spinning=0,gpu='fp16')))
