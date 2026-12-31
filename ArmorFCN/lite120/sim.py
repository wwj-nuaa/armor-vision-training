import os,sys,ctypes as C,time,json
from pathlib import Path
import numpy as np,cv2
d=Path(__file__).resolve().parent
root=d.parent
models=root/'v22'
dllpath=os.add_dll_directory(str(root/'liteov/pkg/openvino/libs'))
ids=[4,7,12,14,20,22,31,35]
videos={i:p for i,p in enumerate(sorted(root.parent.glob('*/*/*/*.mp4'))) if i in ids}
P=C.c_void_p;I=C.c_int
def simulate(src):
    a=np.full((1080,1440,3),114,np.uint8)
    cv2.resize(src,(1440,613),dst=a[233:846],interpolation=cv2.INTER_AREA)
    return a
def link(original):
    lib=C.CDLL(str(root/'liteov/lite.dll' if original else d/'lite120.dll'))
    lib.lite_create.argtypes=[C.c_wchar_p,C.c_wchar_p,I];lib.lite_create.restype=P
    lib.lite_reset.argtypes=[P,C.c_double];lib.lite_reset.restype=None
    lib.lite_run.argtypes=[P,P,I,I,I,P,I,P];lib.lite_run.restype=I
    lib.lite_destroy.argtypes=[P];lib.lite_destroy.restype=None
    lib.lite_error.restype=C.c_char_p
    lib.prep.argtypes=[P,I,I,I,P];lib.prep.restype=None
    if not original:
        lib.lite_threads.argtypes=[P,I];lib.lite_threads.restype=None
    return lib
class Model:
    def __init__(self,kind,nt,nd):
        self.lib=l=link(kind=='Base')
        paths=[d/'Lite.xml' if kind.startswith('Q') else models/'Lite.onnx',d/'tiny.xml' if kind=='QBoth' else models/'tiny.onnx']
        self.ctx=l.lite_create(*map(str,paths),nd)
        if not self.ctx:raise RuntimeError(l.lite_error())
        if kind!='Base':l.lite_threads(self.ctx,nt)
        self.buf=np.empty((256,12));self.ms=np.empty(7)
        self.reset()
    def reset(self):self.lib.lite_reset(self.ctx,120)
    def run(self,a):
        n=self.lib.lite_run(self.ctx,a.ctypes.data,1440,1080,a.strides[0],self.buf.ctypes.data,256,self.ms.ctypes.data)
        if n<0:raise RuntimeError(self.lib.lite_error())
        return n
    def close(self):self.lib.lite_destroy(self.ctx)
def load(p,flag=1):return cv2.imdecode(np.fromfile(p,np.uint8),flag)
if __name__=='__main__':
    cv2.setNumThreads(2)
    a=link(True);b=link(False)
    m=Model('Base',6,4)
    for i,p in videos.items():
        cap=cv2.VideoCapture(str(p),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        ok,src=cap.read();assert ok
        frame=simulate(src[680:2060,300:3540])
        m.reset();n=m.run(frame)
        x,y=[np.empty((3,432,576),'f') for _ in range(2)]
        for lib,t in [(a,x),(b,y)]:lib.prep(frame.ctypes.data,1440,1080,4320,t.ctypes.data)
        assert np.array_equal(x,y)
        print(i,int(cap.get(7)),cap.get(5),frame.shape,n,flush=True)
        cap.release()
    m.close()
