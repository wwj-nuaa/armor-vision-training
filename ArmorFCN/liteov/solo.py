import time
from pathlib import Path
while not Path('stages.csv').exists():
    if 'Traceback' in Path('eval.err').read_text(errors='ignore'):raise RuntimeError('see eval.err')
    time.sleep(5)
from evaluate import *
import json
cv2.setNumThreads(1)
ov=Native(4)
with open('solo.csv','w',newline='') as f:
    wr=csv.writer(f);wr.writerow('video frame prep det decode warp cls temporal total'.split())
    for i,path in videos.items():
        cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,4])
        if not cap.isOpened():cap=cv2.VideoCapture(str(path))
        n=int(cap.get(7));fps=cap.get(5)
        mismatch=0
        with open(f'OV_{i}.jsonl') as old:
            for j in range(n):
                ok,a=cap.read();assert ok
                a=a[680:2060,300:3540]
                if not j:
                    ov.reset(fps)
                    for _ in range(8):ov.run(a)
                    ov.reset(fps)
                r,ms=ov.run(a);wr.writerow([i,j,*ms])
                mismatch+=int(r!=json.loads(next(old))[1])
            assert not old.read()
        f.flush();cap.release();print(i,n,'different predictions',mismatch,time.ctime(),flush=True)
ov.close()
a=np.loadtxt('solo.csv',delimiter=',',skiprows=1)
assert len(a)==18664
print(a.mean(0),np.percentile(a[:,-1],[50,95,99]),np.mean(a[:,-1]>1000/120),'DONE')
