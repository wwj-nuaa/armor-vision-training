from texture32 import plane
from ort32 import *
from export32 import Model32,torch,base
import csv,time
cv2.setNumThreads(6)
torch.set_num_threads(5)
# Only train-disjoint validation footage.
paths=sorted(root.parent.glob('*/*/*/*.mp4'))
samples=[]
for i in [0,6,11,24]:
    v=cv2.VideoCapture(str(paths[i]))
    for j in range(50):
        ok,a=v.read()
        if j%4==0 and ok:samples.append(a[680:2060,300:3540].copy())
    v.release()
def trial(dev,threads,precision):
    m=V32(dev,threads,precision=precision)
    for a in samples[:6]:m.raw(a)
    timings=[];outputs=[]
    for a in samples:
        start=time.perf_counter()
        det,z=m.raw(a)
        timings.append(1000*(time.perf_counter()-start))
        outputs.append([r[-1] for r in det])
    row=[dev,threads,precision,float(np.median(timings)),float(np.mean(timings)),sum(map(len,outputs))]
    print(row,flush=True)
    return row,outputs
cpu=[trial('cpu',t,'fp32') for t in (4,6,8,10)]
gpu=[trial('cuda',1,fp) for fp in ('fp32','fp16')]
assert all(o==cpu[0][1] for r,o in cpu)
with (out/'tuning.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['device','threads','precision','median_ms','mean_ms','pred','changed_frames_vs_cpu'])
    for row,outputs in cpu+gpu:
        w.writerow(row+[sum(a!=b for a,b in zip(cpu[0][1],outputs))])
cfg=json.loads((out/'config.json').read_text())
cfg['threads']=min(cpu,key=lambda x:x[0][3])[0][1]
cfg['gpu']=min([r for r,o in gpu if sum(a!=b for a,b in zip(cpu[0][1],o))<=3],key=lambda r:r[3])[2]
model=Model32().eval()
m=V32()
errors=[]
with torch.no_grad():
    for a in samples[::5]:
        rgb=cv2.cvtColor(cv2.resize(a,(960,416),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)[None]
        gray=plane(a)
        p=model(torch.from_numpy(rgb),torch.from_numpy(gray)).numpy()
        q=m.sess.run(None,dict(rgb=rgb,gray=gray))[0]
        for r in p[p[:,1]>-.8473]:
            errors.append(float(np.max(abs(q[q[:,0]==r[0]][0]-r))))
print('FP32 peak max abs',max(errors))
assert max(errors)<.1
(out/'config.json').write_text(json.dumps(cfg,indent=2))
print(cfg)
