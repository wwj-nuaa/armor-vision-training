import sys,csv,time
from pathlib import Path
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from temporal21 import V21,Temporal
from ort_video import *
clock=time.perf_counter_ns
def run(m,a,size=(960,416),tiny=False):
    t=[clock()]
    h,w=a.shape[:2]
    top=0;rh=size[1]
    if tiny:
        rh=round(size[0]*h/w);top=(size[1]-rh)//2
        img=np.full((size[1],size[0],3),114,np.uint8)
        img[top:top+rh]=cv2.resize(a,(size[0],rh),interpolation=cv2.INTER_AREA)
    else:img=cv2.resize(a,size,interpolation=cv2.INTER_AREA)
    x=np.stack([cv2.LUT(img[:,:,2-i],lut[:,i].copy()) for i in range(3)])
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
if __name__=='__main__':
    m=V21()
    with (out/'profile.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('video frame prep det decode warp cls temporal total'.split())
        for i,path in videos.items():
            cap=cv2.VideoCapture(str(path));m.reset(cap.get(5))
            for j in range(48):
                ok,a=cap.read();assert ok
                r,b=run(m,a[680:2060,300:3540])
                if j>=8:w.writerow([i,j,*b])
            cap.release();f.flush();print(i,flush=True)
    a=np.loadtxt(out/'profile.csv',delimiter=',',skiprows=1)[:,2:]
    print(a.mean(0),np.percentile(a,95,axis=0))
