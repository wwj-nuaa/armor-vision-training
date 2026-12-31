from temporal21 import V21,Temporal
from ort_video import V2ORT
from original_video import Original
from video_data import *
import csv
out=root/'v21'
devices=['cpu','cuda']
models={k+'_'+d:cls(d) for d in devices for k,cls in [('ort',V21),('original',Original)]}
cv2.setNumThreads(6)
keys=list(models)
for i,p in videos.items():
    dest=out/f'speed_{i}.csv'
    if dest.exists():continue
    v=cv2.VideoCapture(str(p))
    n=int(v.get(7))
    fps=v.get(5)
    mismatch=[0,0]
    from contextlib import ExitStack
    with ExitStack() as stack:
        caches={k:stack.enter_context((root/'video_results'/k/f'{i}.jsonl').open()) for k in keys}
        logs={}
        for key in keys+['v21_cpu','v21_cuda']:
            (out/'live'/key).mkdir(parents=True,exist_ok=True)
            logs[key]=stack.enter_context((out/'live'/key/f'{i}.jsonl').open('w'))
        file=stack.enter_context(dest.with_suffix('.tmp').open('w',newline=''))
        writer=csv.writer(file)
        writer.writerow(['video','frame',*keys,'v21_cpu','v21_cuda'])
        for j in range(n):
            ok,a=v.read()
            assert ok
            a=a[680:2060,300:3540]
            if not j:
                for k,fn in models.items():
                    for _ in range(6):fn(a)
                    if k.startswith('ort'):fn.reset(fps)
            ms={}
            offset=j%4
            for k in keys[offset:]+keys[:offset]:
                fn=models[k]
                if k.startswith('ort'):
                    start=time.perf_counter_ns()
                    fn.cls.values=[]
                    raw=V2ORT.__call__(fn,a)
                    mid=time.perf_counter_ns()
                    tracked=fn.tracker.update(raw,fn.cls.values)
                    stop=time.perf_counter_ns()
                    ms[k]=(mid-start)/1e6
                    ms[k.replace('ort','v21')]=(stop-start)/1e6
                else:
                    start=time.perf_counter_ns()
                    raw=fn(a)
                    ms[k]=(time.perf_counter_ns()-start)/1e6
                print(json.dumps([ms[k],raw]),file=logs[k])
                if k.startswith('ort'):
                    key=k.replace('ort','v21')
                    print(json.dumps([ms[key],tracked]),file=logs[key])
                old=json.loads(caches[k].readline())[1]
                if raw!=old:mismatch[int(k.startswith('ort'))]+=1
            writer.writerow([i,j,*[ms[k] for k in keys+['v21_cpu','v21_cuda']]])
            if j%500==0:print(i,j,n,mismatch,flush=True)
        assert not v.read()[0]
    v.release()
    dest.with_suffix('.tmp').replace(dest)
    print('done',i,n,mismatch,flush=True)
allrows=[]
for i in videos:
    with (out/f'speed_{i}.csv').open() as f:allrows.extend(csv.DictReader(f))
assert len(allrows)==18664
with (out/'speed.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','frames','mean_ms','p50_ms','p95_ms','fps'])
    for k in keys+['v21_cpu','v21_cuda']:
        times=np.array([float(r[k]) for r in allrows])
        row=[k,len(times),times.mean(),np.median(times),np.percentile(times,95),1000/times.mean()]
        w.writerow(row)
        print(row)
