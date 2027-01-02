import os
from idle.nextcpu import Next,np,cv2,validate
from fast10.runtime import warp,lut,Image,C
from pathlib import Path
dll=C.CDLL(str(Path(__file__).with_name("dual.dll" if os.name=="nt" else "libdual.so")))
dll.prepare.argtypes=[C.c_void_p,C.c_int,C.c_void_p]
dll.prepare.restype=None
from idle.nextcpu import CPU,core,here
norm=C.CDLL(str(Path(__file__).with_name("norm.dll" if os.name=="nt" else "libnorm.so")))
norm.normalize.argtypes=[C.c_void_p]*3
norm.normalize.restype=None
class Dual(Next):
    def __init__(self,k,n=8):
        super().__init__(k,n)
        m=core.read_model(str(here/(k+'_digits.onnx')))
        m.reshape([2,3,96,96])
        self.cls.net=CPU(m,6)
        self.batch=np.empty((4,3,96,96),np.float32)
        self.buffer=np.full((1,3,288,640),114*np.float32(1/255),np.float32)
    def dual(self,a):
        validate(a)
        x=self.buffer
        dll.prepare(a.ctypes.data,a.strides[0],x.ctypes.data)
        p=self.det(x)[0].T
        p=p[(p[:,4]>.25)|(p[:,5]>.25)]
        if not len(p):return []
        labels=p[:,4:6].argmax(1)
        boxes=p[:,:4].copy()
        boxes[:,:2]-=boxes[:,2:]/2
        boxes[:,:2]+=labels[:,None]*7680
        idx=cv2.dnn.NMSBoxes(boxes.tolist(),p[:,4:6].max(1).tolist(),.25,.7)
        rows=[];crops=[]
        if len(idx)>len(self.batch):self.batch=np.empty((len(idx),3,96,96),np.float32)
        for j in idx[:300]:
            q=np.ascontiguousarray((p[j,6:].reshape(4,2)-np.float32([0,7]))/np.float32(640/3240))
            q=np.clip(q,0,[3240,1380]).astype('f')
            if not cv2.isContourConvex(q) or cv2.contourArea(q)<64:continue
            rows.append([int(labels[j]),q.tolist()])
            tile=warp(a,q)
            norm.normalize(tile.ctypes.data,self.batch[len(rows)-1].ctypes.data,lut.ctypes.data)
        if not rows:return []
        z=self.cls(self.batch[:len(rows)])
        return [r+[int('1347'[d])] for r,d in zip(rows,z.argmax(1))]
