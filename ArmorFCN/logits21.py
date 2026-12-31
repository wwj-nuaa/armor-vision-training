from ort_video import *
from contextlib import ExitStack
outdir=root/'v21'
def classify(session,a,items):
    if not items:return np.empty((0,4))
    crops=[cv2.cvtColor(warp(a,np.float32(q)),cv2.COLOR_BGR2GRAY) for c,q,d in items]
    batch=np.ascontiguousarray(lut[np.stack(crops)].transpose(0,3,1,2))
    return session.run(None,{'x':batch})[0]
if __name__=='__main__':
    sessions={k:V2ORT(k).cls for k in ['cpu','cuda']}
    for i,p in videos.items():
        dest=outdir/f'logits_{i}.jsonl'
        if dest.exists():continue
        v=cv2.VideoCapture(str(p))
        n=int(v.get(7))
        diff=[0,0]
        with ExitStack() as stack:
            src=[stack.enter_context((root/'video_results'/('ort_'+k)/f'{i}.jsonl').open()) for k in sessions]
            f=stack.enter_context(dest.with_suffix('.tmp').open('w'))
            for j in range(n):
                ok,a=v.read()
                assert ok
                roi=a[680:2060,300:3540]
                result=[]
                for z,(s,session) in enumerate(zip(src,sessions.values())):
                    _,items=json.loads(s.readline())
                    logits=classify(session,roi,items)
                    diff[z]+=sum(int('1347'[d])!=item[2] for d,item in zip(logits.argmax(1),items))
                    result.append(logits.tolist())
                print(json.dumps(result),file=f)
                if j%1000==0:print(i,j,n,diff,flush=True)
            assert not v.read()[0] and not any(s.readline() for s in src)
        v.release()
        dest.with_suffix('.tmp').replace(dest)
        print('done',i,n,diff,flush=True)
