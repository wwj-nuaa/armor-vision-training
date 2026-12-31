from validate import *
from types import SimpleNamespace
import csv,video_metrics as vm
from contextlib import ExitStack
names=['Lite','Prep','OV']
dllpath=os.add_dll_directory(str(here/'pkg/openvino/libs'))
lib=link('lite')
lib.lite_create.argtypes=[C.c_wchar_p,C.c_wchar_p,I];lib.lite_create.restype=P
lib.lite_reset.argtypes=[P,C.c_double];lib.lite_reset.restype=None
lib.lite_run.argtypes=[P,P,I,I,I,P,I,P];lib.lite_run.restype=I
lib.lite_destroy.argtypes=[P];lib.lite_destroy.restype=None
lib.lite_error.restype=C.c_char_p
class Native:
    def __init__(self,n):
        self.ctx=lib.lite_create(*[str(here.parent/'v22'/(k+'.onnx')) for k in ('Lite','tiny')],n)
        if not self.ctx:raise RuntimeError(lib.lite_error())
        self.buf=np.empty((256,12));self.ms=np.empty(7)
    def reset(self,fps):lib.lite_reset(self.ctx,fps)
    def run(self,a):
        h,w=a.shape[:2]
        n=lib.lite_run(self.ctx,a.ctypes.data,w,h,a.strides[0],self.buf.ctypes.data,len(self.buf),self.ms.ctypes.data)
        if n<0:raise RuntimeError(lib.lite_error())
        return [[int(x[0]),x[1:9].reshape(4,2).tolist(),int(x[9])] for x in self.buf[:n]],self.ms.tolist()
    def close(self):lib.lite_destroy(self.ctx)
def models():
    cv2.setNumThreads(6)
    opts=ort.SessionOptions();opts.intra_op_num_threads=6
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    det,cls=[ort.InferenceSession(str(here.parent/'v22'/(k+'.onnx')),opts,providers=['CPUExecutionProvider']) for k in ('Lite','tiny')]
    return [SimpleNamespace(det=det,cls=cls,tracker=Temporal()) for _ in range(2)]
if __name__=='__main__' and 'test' in sys.argv:
    m=models()[0]
    cap=cv2.VideoCapture(str(videos[4]));a=cap.read()[1][680:2060,300:3540]
    print(run(m,a,(576,432),True))
    for n in [4,6]:
        ov=Native(n);ov.reset(60)
        print(ov.run(a))
        print(n,np.mean([ov.run(a)[1] for _ in range(60)],0));ov.close()

def fast(m,a,size=(960,416),tiny=False):
    t=[clock()]
    h,w=a.shape[:2]
    top=0;rh=size[1]
    rh=round(size[0]*h/w);top=(size[1]-rh)//2
    x=resize(lib,a,m.buf)
    t.append(clock())
    p=m.det.run(None,{'x':x[None]})[0][0]
    t.append(clock())
    heat=p[0]
    ys,xs=np.where((heat>=-0.84729786)&(heat==cv2.dilate(heat,np.ones((3,3),np.uint8))))
    qs=[]
    for j in np.argsort(-heat[ys,xs]):
        y,x=ys[j],xs[j]
        v=p[:,y,x]
        q=(np.float32([x,y])+v[1:3]+4*v[3:11].reshape(4,2))*np.float32([w/p.shape[2],h/p.shape[1]])
        if tiny:q[:,1]=(q[:,1]-top*h/size[1])*size[1]/rh
        if cv2.isContourConvex(q) and cv2.contourArea(q)>=64:qs.append((int(v[11:].argmax()),q))
    t.append(clock())
    crops=[cv2.cvtColor(warp(a,q),cv2.COLOR_BGR2GRAY) for _,q in qs]
    if hasattr(m,"alt"):
        m.shared=crops,qs
        m.warp_ms=(clock()-t[-1])/1e6
    if qs:
        batch=np.stack([cv2.resize(c,(48,48),interpolation=cv2.INTER_AREA) for c in crops])[:,None].astype('f') if tiny else np.ascontiguousarray(lut[np.stack(crops)].transpose(0,3,1,2))
    t.append(clock())
    z=m.cls.run(None,{'x':batch})[0] if qs else []
    raw=[[c,q.tolist(),int('1347'[d.argmax()])] for (c,q),d in zip(qs,z)]
    t.append(clock())
    result=m.tracker.update(raw,z)
    t.append(clock())
    return result,[*list(np.diff(t)/1e6),(t[-1]-t[0])/1e6]

def report():
    read0=vm.read
    def read(k,i):
        if k=='ref':return read0(k,i)
        with (out/f'{k}_{i}.jsonl').open() as f:return list(map(json.loads,f))
    vm.names=names;vm.read=read
    stats={i:vm.evaluate(i,p) for i,p in videos.items()}
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        with (vm.folder/'summary.csv').open() as src:w.writerow(next(csv.reader(src))+['joint_rate','p99_ms'])
        for k in names:
            def save(i,s):
                w.writerow(vm.row(k,i,s)+[s['right']/max(1,s['ref']),np.percentile(s['ms'],99)])
            for i,r in stats.items():save(i,r[k])
            first=next(iter(stats.values()))[k]
            s={key:sum([r[k][key] for r in stats.values()],[] if isinstance(v,list) else 0) for key,v in first.items()}
            assert len(s['ms'])==18664
            save('all',s)
    with (out/'stages.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('model stat prep det decode warp cls temporal total'.split())
        rows={k:[] for k in names}
        for i in videos:
            with (out/f'frames{i}.csv').open() as src:
                it=csv.reader(src);next(it)
                for j,k,*v in it:rows[k].append(list(map(float,v)))
        for k,a in rows.items():
            w.writerow([k,'mean',*np.mean(a,0)])
            w.writerow([k,'p95',*np.percentile(a,95,axis=0)])

def compare():
    a0,a1=models();a1.buf=np.empty((3,432,576),np.float32)
    ov=Native(4)
    fn=[lambda a:run(a0,a,(576,432),True),lambda a:fast(a1,a,(576,432),True),ov.run]
    for i,path in videos.items():
        final=here/f'frames{i}.csv'
        if final.exists():continue
        cap=cv2.VideoCapture(str(path));fps=cap.get(5);n=int(cap.get(7))
        def reset():
            a0.tracker=Temporal(fps);a1.tracker=Temporal(fps);ov.reset(fps)
        reset()
        with ExitStack() as stack:
            logs=[stack.enter_context((here/f'{k}_{i}.jsonl').open('w')) for k in names]
            f=stack.enter_context(final.with_suffix('.tmp').open('w',newline=''))
            w=csv.writer(f);w.writerow('frame model prep det decode warp cls temporal total'.split())
            for j in range(n):
                ok,a=cap.read();assert ok
                a=a[680:2060,300:3540]
                if j==0:
                    for _ in range(8):
                        for op in fn:op(a)
                    reset()
                for b in range(3):
                    k=(b+j)%3
                    pred,ms=fn[k](a)
                    print(json.dumps([ms[-1],[r[:3] for r in pred]]),file=logs[k])
                    w.writerow([j,names[k],*ms])
                if j%500==0:print(i,j,n,time.ctime(),flush=True)
            assert not cap.read()[0]
        cap.release();final.with_suffix('.tmp').replace(final)
        print('complete',i,time.ctime(),flush=True)
    ov.close()
if __name__=='__main__' and 'test' not in sys.argv:
    compare();report();print('DONE')
