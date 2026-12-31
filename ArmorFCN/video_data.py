from pathlib import Path
import sys,os,json,time
import numpy as np,cv2
root=Path(__file__).resolve().parent
base=root.parent/'dual'
sys.path.insert(0,str(base))
from prep import warp,detect
cv2.setNumThreads(1)
videos={i:p for i,p in enumerate(sorted(root.parent.glob('*/*/*/*.mp4'))) if i in [4,7,12,14,20,22,31,35]}
def reference(a,blue):
    out=[]
    for q in detect(a,blue):
        z=warp(a,q)
        ch=z[:,:,0 if blue else 2]
        diff=cv2.subtract(ch,z[:,:,2 if blue else 0])
        if (diff>85).mean()<.085 or np.percentile(ch,98)<158 or (diff[12:-12,15:-15]>80).mean()<.035:continue
        out.append([blue,q.tolist(),0])
    return out
def run(name,fn):
    folder=root/'video_results'/name
    folder.mkdir(parents=True,exist_ok=True)
    for i,p in videos.items():
        dest=folder/f'{i}.jsonl'
        if dest.exists():continue
        v=cv2.VideoCapture(str(p))
        n=int(v.get(7))
        ts=[]
        with dest.with_suffix('.tmp').open('w') as f:
            for j in range(n):
                ok,a=v.read()
                assert ok,(i,j)
                a=a[680:2060,300:3540]
                b=int('蓝' in str(p))
                if j==0:
                    for _ in range(4):fn(a,b)
                t=time.perf_counter()
                out=fn(a,b)
                ts.append((time.perf_counter()-t)*1000)
                print(json.dumps([ts[-1],out]),file=f)
            assert not v.read()[0]
        v.release()
        dest.with_suffix('.tmp').replace(dest)
        print(name,i,n,np.mean(ts),flush=True)
if __name__=='__main__':run('ref',reference)
