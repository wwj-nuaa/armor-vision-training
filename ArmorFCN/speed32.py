from ort3b import V3B
from ort31 import V31
from ort32 import V32,PlateSupport,out
from temporal21 import V21

from video_data import *
from contextlib import ExitStack
import csv
keys=[k+'_'+d for d in ['cpu','cuda'] for k in ['v21','v3b','v31','v32']]
extra=['adj_cpu','adj_cuda']
def run_all():
    models={k:{'v32':V32,'v31':V31,'v21':V21,'v3b':V3B}[k.split('_')[0]](k.split('_')[1]) for k in keys}
    cv2.setNumThreads(6)
    for i,p in videos.items():
        dest=out/f'speed_{i}.csv'
        if dest.exists():continue
        v=cv2.VideoCapture(str(p))
        n=int(v.get(7))
        fps=v.get(5)
        with ExitStack() as stack:
            logs={}
            support={k:PlateSupport() for k in extra}
            for key in keys+extra:
                (out/'live'/key).mkdir(parents=True,exist_ok=True)
                logs[key]=stack.enter_context((out/'live'/key/f'{i}.jsonl').open('w'))
            file=stack.enter_context(dest.with_suffix('.tmp').open('w',newline=''))
            writer=csv.writer(file)
            writer.writerow(['video','frame',*keys,*extra])
            for j in range(n):
                ok,a=v.read()
                assert ok
                a=a[680:2060,300:3540]
                if not j:
                    for k,fn in models.items():
                        for _ in range(5):fn(a)
                        if hasattr(fn,'reset'):fn.reset(fps)
                ms={}
                offset=j%len(keys)
                for k in keys[offset:]+keys[:offset]:
                    fn=models[k]
                    start=time.perf_counter_ns()
                    result=fn(a)
                    ms[k]=(time.perf_counter_ns()-start)/1e6
                    if k.startswith('v32'):
                        alt=k.replace('v32','adj')
                        paired=support[alt].update(result)
                        ms[alt]=(time.perf_counter_ns()-start)/1e6
                        print(json.dumps([ms[alt],paired]),file=logs[alt])
                    print(json.dumps([ms[k],result]),file=logs[k])
                writer.writerow([i,j,*[ms[k] for k in keys+extra]])
                if j%500==0:print(i,j,n,flush=True)
            assert not v.read()[0]
        v.release()
        dest.with_suffix('.tmp').replace(dest)
        print('done',i,n,flush=True)
    rows=[]
    for i in videos:
        with (out/f'speed_{i}.csv').open() as f:rows.extend(csv.DictReader(f))
    assert len(rows)==18664
    with (out/'speed.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['model','frames','mean_ms','p50_ms','p95_ms','fps'])
        for k in keys+extra:
            t=np.array([float(r[k]) for r in rows])
            row=[k,len(t),t.mean(),np.median(t),np.percentile(t,95),1000/t.mean()]
            w.writerow(row)
            print(row)
if __name__=='__main__':run_all()
