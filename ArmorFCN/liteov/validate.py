from pathlib import Path
import sys,ctypes as C,os,time
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'v22'),str(here.parent)]
from bench import *
out=here
P=C.c_void_p;I=C.c_int
def link(name):
    lib=C.CDLL(str(here/(name+'.dll')))
    lib.prep.argtypes=[P,I,I,I,P];lib.prep.restype=None
    return lib
def resize(lib,a,x):
    h,w=a.shape[:2]
    lib.prep(a.ctypes.data,w,h,a.strides[0],x.ctypes.data)
    return x
if __name__=='__main__':
    cv2.setNumThreads(6)
    lib=link('prep')
    x=np.empty((3,432,576),np.float32)
    for i,p in videos.items():
        cap=cv2.VideoCapture(str(p));ok,a=cap.read();cap.release()
        a=a[680:2060,300:3540]
        def ref():
            b=np.full((432,576,3),114,np.uint8)
            b[93:338]=cv2.resize(a,(576,245),interpolation=cv2.INTER_AREA)
            return np.stack([cv2.LUT(b[:,:,2-j],lut[:,j].copy()) for j in range(3)])
        vals=[]
        for _ in range(13):
            t=clock();z=ref();s=clock();resize(lib,a,x);e=clock()
            vals.append([(s-t)/1e6,(e-s)/1e6])
        print(i,np.mean(vals[3:],0),np.mean(x!=z),np.max(abs(x-z)),flush=True)
