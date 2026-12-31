from ort_video import *
from original_video import Original
import csv
from video_metrics import names,folder
models={'ort_cpu':V2ORT(),'ort_cuda':V2ORT('cuda'),'original_cuda':Original('cuda'),'original_cpu':Original('cpu')}
def frames():
    for i,p in videos.items():
        v=cv2.VideoCapture(str(p))
        n=int(v.get(7))
        for j in np.linspace(0,n-1,16,dtype=int):
            v.set(1,int(j))
            ok,a=v.read()
            assert ok
            yield i,j,a[680:2060,300:3540].copy()
        v.release()
names=names+['ort_cpu_cv1','ort_cuda_cv1']
models['ort_cpu_cv1']=models['ort_cpu']
models['ort_cuda_cv1']=models['ort_cuda']
times={k:[] for k in names}
with open(folder/'isolated.csv','w',newline='') as file:
    w=csv.writer(file)
    w.writerow(['video','frame','model','ms'])
    for idx,(i,j,a) in enumerate(frames()):
        if not idx:
            for fn in models.values():
                for _ in range(10):fn(a)
        s=idx%len(names)
        outputs={}
        for k in names[s:]+names[:s]:
            cv2.setNumThreads(1 if k.endswith('_cv1') else 6)
            t=time.perf_counter()
            result=models[k](a)
            ms=(time.perf_counter()-t)*1000
            outputs[k]=result
            times[k].append(ms)
            w.writerow([i,j,k,ms])
        for key in ['ort_cpu','ort_cuda']:
            if outputs[key]!=outputs[key+'_cv1']:print('diff',key,i,j,flush=True)
        if idx%16==15:print(i,idx+1,flush=True)
with open(folder/'speed.csv','w',newline='') as file:
    w=csv.writer(file)
    w.writerow(['model','n','mean_ms','p50_ms','p95_ms','fps'])
    for k,x in times.items():
        row=[k,len(x),np.mean(x),np.median(x),np.percentile(x,95),1000/np.mean(x)]
        w.writerow(row)
        print(row,flush=True)
