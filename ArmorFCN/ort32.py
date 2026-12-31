from texture32 import plane
from ort_video import ort,cv2,root,np,json
from temporal21 import Temporal
out=root/'v32'
class V32:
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
        name='armor32.onnx'
        if device=='cuda':
            import torch
            assert torch.cuda.is_available()
            providers.insert(0,('CUDAExecutionProvider',{'cudnn_conv_algo_search':'HEURISTIC','use_tf32':'1'}))
            if (precision or config.get('gpu','fp16'))=='fp16':name='armor32_fp16.onnx'
        self.sess=ort.InferenceSession(str(out/name),cfg,providers=providers)
        assert self.sess.get_providers()[0]==('CUDAExecutionProvider' if device=='cuda' else 'CPUExecutionProvider')
        self.sess.disable_fallback()
        print(name,self.sess.get_providers(),cfg.intra_op_num_threads,flush=True)
    def reset(self,fps):
        self.tracker=Temporal(fps)
    def raw(self,a):
        h,w=a.shape[:2]
        img=cv2.cvtColor(cv2.resize(a,(self.w,self.h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        gray=plane(a)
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


class PlateSupport:
    """Optional, for robots whose adjacent plates carry the same number.
    No future frames and no feedback into independent track scores.
    """
    def __init__(self):
        self.previous={}
    def update(self,rows):
        result=[list(r) for r in rows]
        prior,self.previous=self.previous,{}
        if len(rows)<2:return result
        geo=[]
        for c,q,d,tid,s in rows:
            q=np.array(q)
            h=.5*(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]))
            w=.5*(np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[3]-q[2]))
            geo.append((q.mean(0),max(h,1.),w/max(1.,h)))
        pairs=[]
        for j,(p,h,r) in enumerate(geo):
            if h>112 or r>.79:continue
            for k,(p2,h2,r2) in enumerate(geo):
                if k==j or rows[j][0]!=rows[k][0]:continue
                if not (.72<h/h2<1.32 and .76<r2<1.49 and r2>r*1.22):continue
                dx,dy=(p2-p)/((h+h2)*.5)
                if 1.85<abs(dx)<3.91 and abs(dy)<.59 and rows[k][4]>.82:
                    pairs.append((j,k,dx,dy))
        for j,k,dx,dy in pairs:
            if sum(a==j or b==k for a,b,_,_ in pairs)!=1:continue
            key=(rows[j][3],rows[k][3],rows[k][2])
            self.previous[key]=(dx,dy)
            prev=prior.get(key)
            if prev is None or abs(prev[0]-dx)>.36 or abs(prev[1]-dy)>.27:continue
            if rows[j][2]==rows[k][2]:continue
            if geo[j][2]>.55 and rows[j][4]>.88:continue
            result[j][2]=rows[k][2]
            result[j][4]=rows[k][4]
        return result
