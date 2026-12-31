from video_data import *
from PIL import Image
if (root/'ortcuda/onnxruntime/__init__.py').exists():
    sys.path.insert(0,str(root/'ortcuda'))
elif (root/'ortlib/onnxruntime/__init__.py').exists():
    sys.path.insert(0,str(root/'ortlib'))
import onnxruntime as ort
mean=np.float32([.485,.456,.406])
std=np.float32([.229,.224,.225])
lut=((np.arange(256,dtype=np.float32)[:,None]/255-mean)/std)
class V2ORT:
    def __init__(self,device='cpu',threads=6):
        cfg=ort.SessionOptions()
        cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cfg.intra_op_num_threads=threads if device=='cpu' else 1
        cfg.add_session_config_entry('session.intra_op.allow_spinning','0')
        providers=['CPUExecutionProvider']
        if device=='cuda':
            import torch
            assert torch.cuda.is_available()
            providers.insert(0,('CUDAExecutionProvider',{'cudnn_conv_algo_search':'HEURISTIC','use_tf32':'1'}))
        self.det,self.cls=[ort.InferenceSession(str(root/(name+'.onnx')),cfg,providers=providers) for name in ('armor','digit')]
        if device=='cuda':
            assert all(s.get_providers()[0]=='CUDAExecutionProvider' for s in (self.det,self.cls))
        print(ort.__version__,self.det.get_providers(),flush=True)
    def __call__(self,a,b=None):
        h,w=a.shape[:2]
        img=cv2.resize(a,(960,416),interpolation=cv2.INTER_AREA)
        x=np.stack([cv2.LUT(img[:,:,2-i],lut[:,i].copy()) for i in range(3)])
        p=self.det.run(None,{'x':x[None]})[0][0]
        heat=p[0]
        ys,xs=np.where((heat>=-0.84729786)&(heat==cv2.dilate(heat,np.ones((3,3),np.uint8))))
        qs=[];crops=[]
        for j in np.argsort(-heat[ys,xs]):
            y,x=ys[j],xs[j]
            v=p[:,y,x]
            q=(np.float32([x,y])+v[1:3]+4*v[3:11].reshape(4,2))*np.float32([w/240,h/104])
            if not cv2.isContourConvex(q) or cv2.contourArea(q)<64:continue
            qs.append([int(v[11:].argmax()),q.tolist()])
            crops.append(cv2.cvtColor(warp(a,q),cv2.COLOR_BGR2GRAY))
        if not qs:return []
        batch=np.ascontiguousarray(lut[np.stack(crops)].transpose(0,3,1,2))
        digits=self.cls.run(None,{'x':batch})[0].argmax(1)
        return [r+[int('1347'[d])] for r,d in zip(qs,digits)]
if __name__=='__main__':
    device=sys.argv[1]
    m=V2ORT(device)
    if '--check' in sys.argv:
        a=cv2.imdecode(np.fromfile(next((base/'v1/images/test').glob('*.jpg')),np.uint8),1)
        print(m(a))
    else:run('ort_'+device,m)
