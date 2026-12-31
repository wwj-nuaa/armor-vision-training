from ort_video import ort,cv2,root,np,json
from temporal21 import Temporal
out=root/'v31'
class V31:
    def __init__(self,device='cpu',threads=None,fps=60,precision=None,spinning=None):
        config=json.loads((out/'config.json').read_text())
        self.w,self.h=config['width'],config['height']
        self.reset(fps)
        cfg=ort.SessionOptions()
        cfg.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cfg.intra_op_num_threads=(threads or config.get('threads',6)) if device=='cpu' else 1
        if spinning is None:spinning=config.get('spinning',0)
        cfg.add_session_config_entry('session.intra_op.allow_spinning',str(int(spinning if device=='cpu' else 0)))
        providers=['CPUExecutionProvider']
        name='armor31.onnx'
        if device=='cuda':
            import torch
            assert torch.cuda.is_available()
            providers.insert(0,('CUDAExecutionProvider',{'cudnn_conv_algo_search':'HEURISTIC','use_tf32':'1'}))
            if (precision or config.get('gpu','fp16'))=='fp16':name='armor31_fp16.onnx'
        self.sess=ort.InferenceSession(str(out/name),cfg,providers=providers)
        assert self.sess.get_providers()[0]==('CUDAExecutionProvider' if device=='cuda' else 'CPUExecutionProvider')
        self.sess.disable_fallback()
        print(name,self.sess.get_providers(),cfg.intra_op_num_threads,flush=True)
    def reset(self,fps):
        self.tracker=Temporal(fps)
    def raw(self,a):
        h,w=a.shape[:2]
        img=cv2.cvtColor(cv2.resize(a,(self.w,self.h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        if gray.shape!=(1380,3240):gray=cv2.resize(gray,(3240,1380))
        peaks=self.sess.run(None,{'rgb':img[None],'gray':gray})[0]
        det=[];logits=[]
        for row in peaks:
            if row[1]<-.84729786:break
            y,x=divmod(int(row[0]),self.w//4)
            v=row[1:]
            q=(np.float32([x,y])+v[1:3]+4*v[3:11].reshape(4,2))*np.float32([4*w/self.w,4*h/self.h])
            if not cv2.isContourConvex(q) or cv2.contourArea(q)<64:continue
            det.append([int(v[11:13].argmax()),q.tolist(),int('1347'[v[13:].argmax()])])
            logits.append(v[13:])
        return det,logits
    def __call__(self,a):
        return self.tracker.update(*self.raw(a))

