from ort_video import *
from original_video import Original
models={'ort_cpu':V2ORT(),'ort_cuda':V2ORT('cuda'),'original_cuda':Original('cuda')}
from contextlib import ExitStack
for i,p in videos.items():
    dest={k:root/'video_results'/k/f'{i}.jsonl' for k in models}
    dest={k:v for k,v in dest.items() if not v.exists()}
    if not dest:continue
    for path in dest.values():path.parent.mkdir(exist_ok=True)
    with ExitStack() as stack:
        files={k:stack.enter_context(path.with_suffix('.tmp').open('w')) for k,path in dest.items()}
        v=cv2.VideoCapture(str(p))
        n=int(v.get(7))
        for j in range(n):
            ok,a=v.read()
            assert ok
            a=a[680:2060,300:3540]
            for k,file in files.items():
                if not j:
                    for _ in range(4):models[k](a)
                t=time.perf_counter()
                out=models[k](a)
                print(json.dumps([(time.perf_counter()-t)*1000,out]),file=file)
            if j%500==0:print(i,j,n,flush=True)
        assert not v.read()[0]
        v.release()
    for path in dest.values():path.with_suffix('.tmp').replace(path)
    print('done',i,n,flush=True)
