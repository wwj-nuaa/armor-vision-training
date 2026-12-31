from bench import *
import video_metrics as vm
from contextlib import ExitStack
from types import SimpleNamespace
sizes={'V21':(960,416),'V21Tiny':(960,416),'S':(640,480),'Lite':(576,432)}
names=list(sizes)
def compare():
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=6
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    def load(p):return ort.InferenceSession(str(p),opts,providers=['CPUExecutionProvider'])
    model=V21()
    tiny=load(out/'tiny.onnx')
    models={'V21':model,'S':SimpleNamespace(det=load(out/'S.onnx'),cls=tiny),'Lite':SimpleNamespace(det=load(out/'Lite.onnx'),cls=tiny)}
    cv2.setNumThreads(6)
    assert list(videos)==[4,7,12,14,20,22,31,35]
    for i,path in videos.items():
        final=out/f'frames{i}.csv'
        if final.exists():continue
        cap=cv2.VideoCapture(str(path));fps=cap.get(5);N=int(cap.get(7))
        def reset():
            for m in models.values():m.tracker=Temporal(fps)
            model.alt=Temporal(fps)
        reset()
        with ExitStack() as stack:
            files={k:stack.enter_context((out/f'{k}_{i}.jsonl').open('w')) for k in names}
            f=stack.enter_context(final.with_suffix('.tmp').open('w',newline=''))
            wr=csv.writer(f);wr.writerow('frame model prep det decode warp cls temporal total'.split())
            keys=list(models)
            for j in range(N):
                ok,a=cap.read();assert ok
                a=a[680:2060,300:3540]
                if not j:
                    for _ in range(6):
                        for k,m in models.items():run(m,a,sizes[k],k!='V21')
                    reset()
                def save(k,r,b):
                    wr.writerow([j,k,*b])
                    print(json.dumps([b[-1],[row[:3] for row in r]]),file=files[k])
                for k in keys[j%3:]+keys[:j%3]:
                    m=models[k]
                    r,b=run(m,a,sizes[k],k!='V21')
                    save(k,r,b)
                    if k=='V21':
                        t0=clock()
                        crops,qs=m.shared
                        if crops:
                            batch=np.stack([cv2.resize(c,(48,48),interpolation=cv2.INTER_AREA) for c in crops])[:,None].astype('f')
                        t1=clock()
                        z=tiny.run(None,{'x':batch})[0] if crops else []
                        raw=[[c,q.tolist(),int('1347'[d.argmax()])] for (c,q),d in zip(qs,z)]
                        t2=clock()
                        r=m.alt.update(raw,z)
                        t3=clock()
                        parts=b[:3]+[m.warp_ms+(t1-t0)/1e6,(t2-t1)/1e6,(t3-t2)/1e6]
                        save('V21Tiny',r,parts+[sum(parts)])
                if j%250==0:print(i,j,N,time.ctime(),flush=True)
            assert not cap.read()[0]
        cap.release();final.with_suffix('.tmp').replace(final)
        print('complete',i,flush=True)
def report():
    read0=vm.read
    def read(k,i):
        if k=='ref':return read0(k,i)
        with (out/f'{k}_{i}.jsonl').open() as f:return list(map(json.loads,f))
    vm.names=names;vm.read=read
    stats={i:vm.evaluate(i,p) for i,p in videos.items()}
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f)
        with (vm.folder/'summary.csv').open() as src:w.writerow(next(csv.reader(src))+['joint_rate','p99_ms'])
        for k in names:
            def save(i,s):
                w.writerow(vm.row(k,i,s)+[s['right']/max(1,s['ref']),np.percentile(s['ms'],99)])
            for i,r in stats.items():save(i,r[k])
            first=next(iter(stats.values()))[k]
            s={key:sum([r[k][key] for r in stats.values()],[] if isinstance(v,list) else 0) for key,v in first.items()}
            assert len(s['ms'])==18664
            save('all',s)
    with (out/'stages.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('model stat prep det decode warp cls temporal total'.split())
        rows={k:[] for k in names}
        for i in videos:
            with (out/f'frames{i}.csv').open() as src:
                it=csv.reader(src);next(it)
                for j,k,*v in it:rows[k].append(list(map(float,v)))
        for k,a in rows.items():
            w.writerow([k,'mean',*np.mean(a,0)])
            w.writerow([k,'p95',*np.percentile(a,95,axis=0)])
if __name__=='__main__':
    compare();report()
