from ort3b import *
from model3b import load_samples,ArmorV3B,norm,torch
import csv,time
cv2.setNumThreads(6)
torch.set_num_threads(6)
config=json.loads((out/'config.json').read_text())
val=load_samples('val')
model=ArmorV3B().eval()
model.load_state_dict(torch.load(out/'best.pt',map_location='cpu',weights_only=True)['model'])
def trial(device,threads,fp,spin):
    m=V3B(device,threads,precision=fp,spinning=spin)
    for j in range(6):m.raw(val[j][0])
    times=[];tp=matched=pred=0
    for i,(a,labels) in enumerate(val):
        t=time.perf_counter()
        det,z=m.raw(a)
        times.append((time.perf_counter()-t)*1000)
        pred+=len(det)
        available=set(range(len(labels)))
        for c,q,d in det:
            q=np.array(q)
            options=[]
            for j in available:
                r,color,digit=labels[j]
                if color!=c:continue
                inter=np.maximum(0,np.minimum(q.max(0),r.max(0))-np.maximum(q.min(0),r.min(0))).prod()
                options.append((inter/(np.ptp(r,axis=0).prod()+np.ptp(q,axis=0).prod()-inter),j))
            iou,j=max(options,default=(0,-1))
            if iou>=.5:
                available.remove(j)
                matched+=1
                tp+=int(d==int('1347'[labels[j][2]]))
    # Independent PyTorch comparison on first 8 validation images.
    errors=[]
    for a,_ in val[:8]:
        rgb=cv2.cvtColor(cv2.resize(a,(m.w,m.h),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)[None]
        with torch.inference_mode():p=model(norm(torch.from_numpy(rgb)))[0].flatten(1).numpy()
        rows=m.sess.run(None,{'rgb':rgb})[0]
        for r in rows:
            if r[1]>-.8473:errors.append(abs(p[:,int(r[0])]-r[1:]).max())
    row=[device,threads,fp,spin,float(np.median(times)),float(np.mean(times)),pred,matched,tp,float(max(errors))]
    print(row,flush=True)
    return row
cpu=[trial('cpu',t,'fp32',s) for t,s in [(4,0),(6,0),(8,0),(6,1)]]
gpu=[trial('cuda',1,fp,0) for fp in ['fp32','fp16']]
with (out/'tuning.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('device threads precision spin p50_ms mean_ms pred matched correct max_abs'.split())
    w.writerows(cpu+gpu)
assert cpu[0][-1]<.01 and cpu[0][7]>=100
c=min(cpu,key=lambda x:x[4])
g=min([v for v in gpu if v[8]>=gpu[0][8]-1 and v[7]>=gpu[0][7]-1],key=lambda x:x[4])
config.update(threads=c[1],spinning=c[3],gpu=g[2])
(out/'config.json').write_text(json.dumps(config,indent=2))
print('selected',config)
